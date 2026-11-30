# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deferred vs immediate RecoverSSM verify/commit device-kernel latency table.

Protocol from the PR #22516 description ("device kernel performance"),
mirroring ``benchmarks/benchmark_kda_recoverssm_graph.py``; both paths come
from this checkout's operators instead of two checkouts:

* ``immediate``: a plain verify per layer plus the per-step state commit
  (the commit kernel folds the accepted records into the checkpoint).
* ``deferred``: a fused-replay verify per layer (it folds the previous
  step's pending records in-kernel) plus the one-warp defer kernel (the
  commit becomes a pending count).

* Each case runs 24 executions per path in 12 order-balanced pairs; within
  a pair each path runs once first and once second (an ABBA block), so
  ordering cannot bias the medians.
* Before timing, each case settles the card with sustained full steps for
  ``--settle`` seconds, so the frequency governor reaches steady state
  instead of being measured on its boost ramp.
* Durations are the pure device execution times of the kernels, read from
  the ``kernel_details.csv`` that ``torch_npu.profiler`` (Level0) exports
  for the run — the same number ``msprof`` shows. Host dispatch and
  launch-queue gaps cannot enter the timing. Traces land under
  ``npu_profile_trace``.
* Verify is the median of the per-execution mean over the L layer calls,
  commit runs once across the layers, and the total is the median of each
  execution's sum of L verify calls plus one commit.
* Timing excludes the commit plan, the conv compaction and the state
  reset: the plan and conv kernels are no-op'd after warmup, and the
  deferred path restores the warmup replay plan from a snapshot instead
  of rebuilding it (the defer kernel zeroes the plan it consumes), so both
  paths replay/commit the same counts every execution.
* ``--aligned`` runs the immediate commit in its serving (block-table)
  form: the fold splits into the main launch plus the boundary launch
  that fires alongside it every step (the fast of the two commit kernels
  a serving profile shows). ``--crossings`` rows actually cross a mamba
  block boundary, so the boundary launch folds real work instead of
  early-exiting; without it the aligned run measures the launch floor.
  The default keeps the single-launch unaligned form, which does the
  same total fold minus the boundary launch.
* ``--full-step`` measures each path's complete per-step kernel set as
  serving runs it, instead of the verify-plus-commit protocol above:
  the immediate step is verify, then the commit's plan kernel, conv
  compaction, main fold and aligned boundary launch; the deferred step
  is the replay plan and conv compaction (at the first KDA layer), the
  fused verify, then the commit's plan kernel and the defer kernel (the
  commit entry fires its plan before the pending branch) - the replay
  plan is rebuilt from the pending counts every execution, the way the
  engine rebuilds it every step. Implies ``--aligned``. Serving
  additionally runs a page-advance postprocess (~2 us, path ownership
  unconfirmed) and spec-decode bookkeeping both paths pay; those stay
  outside the table.
* ``--batch N`` reruns the whole table at N batch rows, overriding the
  built-in tiles - editing SHAPES by hand dirties the checkout and
  blocks pulls.
* ``rate r``: the batch's mean acceptance rate is r, stepping 0.2 from 0.2
  to 1.0 (the accepted tokens are spread across requests as evenly as
  possible, consecutive rows differing by one). K=V=128 throughout.
* Both paths enable the A5 vector records: the verify kernel stores the
  bfloat16 decay and normalized-key records that the fused replay and the
  commit promote to FP32 instead of recomputing the per-token gate.

The deferred path runs in steady state (every verify replays the previous
step's accepted counts), which is what the engine does between flushes.

Run under ``ASCEND_RT_VISIBLE_DEVICES`` to pick the card (device npu:0).
"""

import argparse
import contextlib
import csv
import gc
import os
import statistics
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import torch
import torch_npu  # noqa: F401
from torch_npu.profiler import (
    ProfilerActivity,
    profile,
    tensorboard_trace_handler,
)

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

import vllm_ascend.ops.triton.kda.recoverssm as recoverssm_module
from vllm_ascend.ops.triton.kda.recoverssm import (
    KDARecoverSSMCommitContext,
    kda_recoverssm_verify,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

init_device_properties_triton()

SHAPES = (
    # B, L, H, K, V, Q
    (30, 23, 12, 128, 128, 4),
    (12, 11, 32, 128, 128, 6),
    (12, 11, 64, 128, 128, 6),
)
LOWER_BOUND = -5.0
# Recorded serving page strides for the H32/H64 checkpoint pools.
SERVING_PAGE_STRIDE = {32: 625152, 64: 1250304}
# Serving's paged mamba cache block size; the aligned commit crosses it.
MAMBA_BLOCK_SIZE = 256
PLAN_KERNELS = ("_prepare_commit_plan_kernel", "_compact_conv_state_kernel")
TRACE_ROOT = "npu_profile_trace"
TRACE_CSVS = ("kernel_details.csv", "op_summary.csv")
# Name fragments identifying the measured kernels in the trace CSVs.
VERIFY_MARK = "recoverssm_verify"
COMMIT_MARK = "commit_kda_state"
DEFER_MARK = "defer_commit"
PLAN_COMMIT_MARK = "prepare_commit_plan"
PLAN_FLUSH_MARK = "prepare_flush_plan"
CONV_MARK = "compact_conv_state"


def _profiler_options() -> dict:
    """Level0 (kernel durations only) where this torch_npu has it."""
    try:
        from torch_npu.profiler import AiCMetrics, ProfilerLevel, _ExperimentalConfig

        return {
            "experimental_config": _ExperimentalConfig(
                profiler_level=ProfilerLevel.Level0,
                aic_metrics=AiCMetrics.AiCoreNone,
            )
        }
    except (ImportError, AttributeError, TypeError, ValueError):
        return {}


# The acceptance sweep: the batch's mean acceptance rate, stepping 0.2 (the
# axis production actually moves on; the bimodal zero/full splits it never
# produces are gone).
RATE_LEVELS = (0.2, 0.4, 0.6, 0.8, 1.0)
RATE_PATTERN = "rate {rate:.1f}"


def acceptance_counts(pattern: str, batch: int, spec_query_len: int) -> list[int]:
    prefix, _, tail = pattern.partition(" ")
    if prefix != "rate" or not tail:
        raise ValueError(f"unknown acceptance pattern: {pattern}")
    total = round(float(tail) * spec_query_len * batch)
    base, extra = divmod(total, batch)
    # Spread the total as evenly as possible: rows differ by one token.
    return [base + 1] * extra + [base] * (batch - extra)


@dataclass
class Case:
    label: str
    layers: list
    context: Any
    starts: torch.Tensor
    indices: torch.Tensor
    counts: torch.Tensor
    outputs: list
    resets: list
    # Deferred-only: per-request record slots, the pending counts, and the
    # steady-state replay plan snapshot (the plan kernels are skipped while
    # measuring, so each execution restores the plan from the snapshot).
    record_rows: torch.Tensor | None = None
    pending: torch.Tensor | None = None
    plan: tuple[torch.Tensor, ...] | None = field(default=None, repr=False)
    # Immediate-only: serving passes a block table, so the commit takes its
    # aligned form and fires the boundary launch next to the main fold.
    align_commit: dict | None = None

    def launch_verify_layer(self, layer) -> None:
        kwargs = {}
        if self.label == "deferred":
            context = self.context
            kwargs = dict(
                record_indices=self.record_rows,
                replay_commit_lens=context.commit_lens,
                replay_final_state_indices=context.final_state_indices,
                replay_boundary_state_indices=context.boundary_state_indices,
                replay_boundary_recovery_lens=context.boundary_recovery_lens,
            )
        kda_recoverssm_verify(
            *layer.verify_inputs,
            layer.gate_lower_bound,
            layer.kv_cache[1],
            layer.kv_cache[2],
            layer.kv_cache[3],
            self.starts,
            self.indices,
            layer.spec_query_len,
            out=layer.verify_out,
            decay_cache=layer.kv_cache[4],
            normalized_key_cache=layer.kv_cache[5],
            store_raw_gate=False,
            **kwargs,
        )

    def launch_verify(self) -> None:
        for layer in self.layers:
            self.launch_verify_layer(layer)

    def commit(self) -> None:
        if self.label == "deferred":
            self.context.commit(
                self.counts,
                self.indices,
                self.starts,
                record_rows=self.record_rows,
                pending=self.pending,
            )
        else:
            self.context.commit(
                self.counts, self.indices, self.starts, **(self.align_commit or {})
            )

    def step(self) -> None:
        """One engine step (warmup only): compact, verify, commit."""
        if self.label == "deferred":
            self.context.compact_conv(self.indices, self.record_rows, self.pending)
        self.launch_verify()
        self.commit()

    def snapshot_plan(self) -> None:
        context = self.context
        self.plan = (
            context.commit_lens.clone(),
            context.final_state_indices.clone(),
            context.boundary_state_indices.clone(),
            context.boundary_recovery_lens.clone(),
        )

    def arm_replay(self) -> None:
        context = self.context
        live = (
            context.commit_lens,
            context.final_state_indices,
            context.boundary_state_indices,
            context.boundary_recovery_lens,
        )
        for saved, current in zip(self.plan, live):
            current.copy_(saved)

    def reset_state(self) -> None:
        for layer, (initial_state, initial_conv) in zip(self.layers, self.resets):
            layer.kv_cache[1].copy_(initial_state)
            layer.kv_cache[0].copy_(initial_conv)


def build_case(
    shape: tuple, pattern: str, label: str, aligned: bool = False, crossings: int = 0
) -> Case:
    batch, num_layers, heads, key_dim, value_dim, spec_query_len = shape
    if key_dim != value_dim:
        raise ValueError("the table only covers square K/V heads")
    device, dtype = "npu", torch.bfloat16
    slots = batch + 2
    page_stride = SERVING_PAGE_STRIDE.get(heads)
    wide_stride = None if page_stride is None else 2 * page_stride
    torch.manual_seed(20261126 + num_layers)

    def allocate(shape, dtype, strides):
        if page_stride is None:
            return torch.empty(shape, dtype=dtype, device=device)
        return torch.empty_strided(shape, strides, dtype=dtype, device=device)

    starts = torch.arange(batch + 1, dtype=torch.int32, device=device) * spec_query_len
    indices = torch.arange(1, batch + 1, dtype=torch.int32, device=device)
    counts = torch.tensor(
        acceptance_counts(pattern, batch, spec_query_len),
        dtype=torch.int32,
        device=device,
    )
    layers, outputs, resets = [], [], []
    for _ in range(num_layers):
        state = allocate(
            (slots, heads, value_dim, key_dim),
            torch.float32,
            (page_stride, value_dim * key_dim, key_dim, 1),
        )
        state.copy_(torch.randn(state.shape, dtype=torch.float32, device=device) * 0.05)
        correction = allocate(
            (slots, heads, spec_query_len, value_dim),
            torch.float32,
            (page_stride, spec_query_len * value_dim, value_dim, 1),
        )
        kg = allocate(
            (slots, heads, spec_query_len, 2 * key_dim),
            dtype,
            (wide_stride, spec_query_len * 2 * key_dim, 2 * key_dim, 1),
        )
        # A5 vector records the fused replay and the commit consume instead of
        # recomputing the per-token gate; contiguous bfloat16, no page stride.
        decay = torch.empty(
            (slots, heads, spec_query_len, key_dim), dtype=torch.bfloat16, device=device
        )
        normalized_key = torch.empty_like(decay)
        conv = allocate(
            (slots, 3 * heads * key_dim, spec_query_len + 2),
            dtype,
            (wide_stride, 1, 3 * heads * key_dim),
        )
        conv.copy_(torch.randn(conv.shape, dtype=dtype, device=device))
        stored_conv = conv if is_conv_state_dim_first() else conv.transpose(-1, -2)
        projections = torch.randn(
            1, batch * spec_query_len, 4 * heads * key_dim, dtype=dtype, device=device
        )
        q, k, v, raw_g = (
            part.view(1, batch * spec_query_len, heads, key_dim)
            for part in projections.split(heads * key_dim, dim=-1)
        )
        raw_beta = torch.randn(
            1, batch * spec_query_len, heads, dtype=dtype, device=device
        )
        a_log = torch.randn(heads, device=device) * 0.1
        dt_bias = torch.randn(heads * key_dim, device=device) * 0.1
        layer = SimpleNamespace(
            kv_cache=(stored_conv, state, correction, kg, decay, normalized_key),
            A_log=a_log,
            dt_bias=dt_bias,
            gate_lower_bound=LOWER_BOUND,
            local_num_heads=heads,
            head_dim=key_dim,
            spec_query_len=spec_query_len,
            verify_inputs=(q, k, v, raw_g, raw_beta, a_log, dt_bias),
            verify_out=torch.empty_like(v),
        )
        layers.append(layer)
        outputs.append(layer.verify_out)
        resets.append((state.clone(), stored_conv.clone()))
    context = KDARecoverSSMCommitContext.create(
        layers, spec_query_len=spec_query_len, max_num_reqs=batch
    )
    case = Case(
        label=label,
        layers=layers,
        context=context,
        starts=starts,
        indices=indices,
        counts=counts,
        outputs=outputs,
        resets=resets,
    )
    if label == "deferred":
        case.record_rows = torch.arange(batch, dtype=torch.int32, device=device)
        case.pending = torch.zeros(slots, dtype=torch.int32, device=device)
    if label == "immediate" and aligned:
        # Serving's commit runs with a block table: the fold splits into the
        # main launch plus a boundary launch that fires every step, mostly
        # to early-exit (the fast of the two commit kernels in a serving
        # profile). Crossing rows put real fold work into the boundary
        # launch and need a spare state slot for the new page.
        if crossings > 2:
            raise ValueError("at most two crossings fit the spare state slots")
        if crossings > batch:
            raise ValueError(
                f"crossings ({crossings}) cannot exceed the batch rows ({batch})"
            )
        block_table = torch.empty((batch, 2), dtype=torch.int32, device=device)
        block_table[:, 0] = indices
        block_table[:, 1] = indices
        num_computed = torch.full((batch,), 128, dtype=torch.int32, device=device)
        for row, spare in enumerate((0, slots - 1)[:crossings]):
            num_computed[row] = MAMBA_BLOCK_SIZE - 1
            block_table[row, 1] = spare
        case.align_commit = dict(
            block_table=block_table,
            num_computed_tokens=num_computed,
            mamba_block_size=MAMBA_BLOCK_SIZE,
        )
    return case


@contextlib.contextmanager
def skipped_kernels(module, names):
    class Skip:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: None

    originals = [(name, getattr(module, name, None)) for name in names]
    try:
        for name, original in originals:
            if original is not None:
                setattr(module, name, Skip())
        yield
    finally:
        for name, original in originals:
            if original is not None:
                setattr(module, name, original)


def _trace_csvs(root: str) -> set[str]:
    """Every kernel-duration CSV under the trace root, any nesting."""
    found = set()
    for dirpath, _, names in os.walk(root):
        for name in names:
            if name in TRACE_CSVS:
                found.add(os.path.join(dirpath, name))
    return found


def _new_kernel_rows(root: str, known: set[str]) -> list[tuple[str, float, float]]:
    """(name, duration us, start us) rows from the trace this case wrote."""
    fresh: dict[str, list[str]] = {}
    for path in _trace_csvs(root) - known:
        fresh.setdefault(os.path.dirname(path), []).append(path)
    picked = []
    for _, paths in sorted(fresh.items()):
        for preferred in TRACE_CSVS:
            match = [p for p in paths if os.path.basename(p) == preferred]
            if match:
                picked.append(match[0])
                break
    if not picked:
        raise RuntimeError(
            f"torch_npu.profiler wrote no trace CSV under {root!r};"
            " check that profiling (MSPTI) is available on this system"
        )
    rows = []
    for path in picked:
        rows.extend(_read_kernel_rows(path))
    rows.sort(key=lambda row: row[2])
    return rows


def _read_kernel_rows(path: str) -> list[tuple[str, float, float]]:
    with open(path, newline="", encoding="utf-8") as handle:
        records = list(csv.reader(handle))
    if len(records) < 2:
        return []
    header = [column.strip().lower() for column in records[0]]
    marks = (
        VERIFY_MARK,
        COMMIT_MARK,
        DEFER_MARK,
        PLAN_COMMIT_MARK,
        PLAN_FLUSH_MARK,
        CONV_MARK,
    )
    # Header spellings differ across CANN versions, so find the kernel
    # name column by the data it carries.
    name_col = None
    for col in range(len(records[0])):
        if any(
            len(record) > col and any(mark in record[col] for mark in marks)
            for record in records[1:]
        ):
            name_col = col
            break
    duration_col = start_col = None
    for col, column in enumerate(header):
        if duration_col is None and "duration" in column:
            duration_col = col
        elif start_col is None and "start" in column:
            start_col = col
    if name_col is None or duration_col is None:
        raise RuntimeError(f"unrecognized trace CSV {path!r}: header {header[:8]}")
    rows = []
    for position, record in enumerate(records[1:]):
        if len(record) <= max(name_col, duration_col):
            continue
        name = record[name_col]
        if not any(mark in name for mark in marks):
            continue
        start = (
            float(record[start_col])
            if start_col is not None and len(record) > start_col
            else float(position)
        )
        rows.append((name, float(record[duration_col]), start))
    return rows


def _step_kernels(
    label: str, num_layers: int, aligned: bool, full_step: bool
) -> list[str]:
    """The kernel-name marks one execution launches, in order.

    The protocol runs verify plus the commit/defer kernel(s) only; the full
    step runs each path's serving sequence: the deferred step plans and
    compacts before the fused verify consumes the plan, then pays the
    commit's plan kernel ahead of the defer kernel (the commit entry
    fires it before the pending branch), while the immediate step
    commits after the verify (plan kernel, conv compaction, main fold,
    and the aligned boundary launch).
    """
    if full_step and label == "deferred":
        return (
            [PLAN_FLUSH_MARK, CONV_MARK]
            + [VERIFY_MARK] * num_layers
            + [PLAN_COMMIT_MARK, DEFER_MARK]
        )
    marks = [VERIFY_MARK] * num_layers
    if full_step:
        marks += [PLAN_COMMIT_MARK, CONV_MARK]
    if label == "deferred":
        return marks + [DEFER_MARK]
    return marks + [COMMIT_MARK] * (2 if aligned else 1)


def _assign_rows(
    rows: list[tuple[str, float, float]],
    sequence: list[str],
    num_layers: int,
    aligned: bool = False,
    full_step: bool = False,
) -> dict[str, list]:
    """Walk the trace in execution order, per the step's kernel template."""
    records = {label: [] for label in ("immediate", "deferred")}
    position = 0
    for label in sequence:
        verify, parts = [], []
        for mark in _step_kernels(label, num_layers, aligned, full_step):
            name, duration, _ = rows[position]
            if mark not in name:
                raise RuntimeError(
                    f"expected a {mark} kernel at trace row {position},"
                    f" got {name!r}"
                )
            if mark == VERIFY_MARK:
                verify.append(duration)
            else:
                parts.append(duration)
            position += 1
        records[label].append((verify, parts))
    if position != len(rows):
        raise RuntimeError(
            f"the trace holds {len(rows)} measured kernels but the run"
            f" sequence accounts for {position}"
        )
    return records


def _medians(records: list) -> tuple:
    verify_means, commit_times, totals, commit_parts = [], [], [], []
    for verify_us, commit_part_us in records:
        verify_means.append(statistics.mean(verify_us))
        commit_times.append(sum(commit_part_us))
        totals.append(sum(verify_us) + sum(commit_part_us))
        commit_parts.append(commit_part_us)
    part_medians = tuple(
        statistics.median([parts[i] for parts in commit_parts])
        for i in range(len(commit_parts[0]))
    )
    return (
        statistics.median(verify_means),
        statistics.median(commit_times),
        statistics.median(totals),
        part_medians,
    )


@torch.inference_mode()
def measure_case(args: argparse.Namespace, shape: tuple, pattern: str) -> dict:
    aligned = args.aligned or args.full_step
    cases = (
        build_case(
            shape, pattern, "immediate", aligned=aligned, crossings=args.crossings
        ),
        build_case(shape, pattern, "deferred"),
    )
    for case in cases:
        # Warmup with the real plan kernels: sustained steps settle the
        # card's frequency governor before the timed window, and put the
        # deferred path in steady state (pending = counts) with a valid
        # plan for the measured executions. The protocol mode then skips
        # the plan and conv kernels while measuring and restores the
        # replay plan from a snapshot; the full-step mode measures the
        # same kernel sequence the warmup just ran.
        deadline = time.perf_counter() + args.settle
        while time.perf_counter() < deadline:
            case.step()
        if case.label == "deferred" and not args.full_step:
            case.context.compact_conv(case.indices, case.record_rows, case.pending)
            case.snapshot_plan()
        torch.npu.synchronize()
        if not all(torch.isfinite(output).all().item() for output in case.outputs):
            raise RuntimeError(
                f"non-finite verify output for {shape} {pattern} ({case.label})"
            )

    def queue_execution(case: Case) -> None:
        case.reset_state()
        if case.label == "deferred":
            if args.full_step:
                # The real step: the replay plan is rebuilt from the pending
                # counts the previous defer kernel left, then consumed.
                case.context.compact_conv(case.indices, case.record_rows, case.pending)
            else:
                case.arm_replay()
        case.launch_verify()
        case.commit()

    # ABBA: each path runs once first and once second per pair, so ordering
    # cannot bias the medians. The kernels land in the trace in exactly
    # this order, which is how rows are attributed to a path.
    sequence = []
    for _ in range(args.pairs):
        sequence += ["immediate", "deferred", "deferred", "immediate"]
    by_label = {case.label: case for case in cases}
    known = _trace_csvs(TRACE_ROOT)
    skip = (
        contextlib.nullcontext()
        if args.full_step
        else skipped_kernels(recoverssm_module, PLAN_KERNELS)
    )
    with profile(
        activities=[ProfilerActivity.NPU],
        on_trace_ready=tensorboard_trace_handler(TRACE_ROOT),
        **_profiler_options(),
    ), skip:
        for label in sequence:
            queue_execution(by_label[label])
        torch.npu.synchronize()
    rows = _new_kernel_rows(TRACE_ROOT, known)
    records = _assign_rows(
        rows,
        sequence,
        num_layers=len(by_label["immediate"].layers),
        aligned=aligned,
        full_step=args.full_step,
    )
    del cases
    gc.collect()
    torch.npu.empty_cache()
    return {label: _medians(entries) for label, entries in records.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs", type=int, default=12, help="order-balanced ABBA pairs per case"
    )
    parser.add_argument(
        "--settle",
        type=float,
        default=1.0,
        help="seconds of warmup per case to settle the frequency governor",
    )
    parser.add_argument("--filter", type=str, help="substring filter for case labels")
    parser.add_argument(
        "--aligned",
        action="store_true",
        help="run the immediate commit in its serving (block-table) form:"
        " the boundary launch always fires next to the main fold",
    )
    parser.add_argument(
        "--crossings",
        type=int,
        default=0,
        help="with --aligned: rows whose accepted tokens cross a mamba block"
        " boundary, putting real fold work into the boundary launch (max 2)",
    )
    parser.add_argument(
        "--full-step",
        action="store_true",
        help="measure each path's full serving step - plan, conv compaction,"
        " verify, and the aligned commits / defer - instead of the"
        " verify-plus-commit-only protocol (implies --aligned)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        help="batch rows for every shape, overriding the built-in tiles"
        " (hand-editing SHAPES dirties the checkout and blocks pulls)",
    )
    args = parser.parse_args()
    if args.batch is not None and args.batch < 1:
        parser.error("--batch must be at least 1")
    return args


def shape_label(shape: tuple) -> str:
    batch, num_layers, heads, _, _, spec_query_len = shape
    return f"{batch} / {num_layers} / {heads} / {spec_query_len}"


def main() -> None:
    args = parse_args()
    if not torch.npu.is_available():
        raise SystemExit("requires an Ascend NPU")
    print(f"operators: {recoverssm_module.__file__}")
    print("immediate: plain verify + per-step state commit")
    print("deferred : fused-replay verify + one-warp defer commit")
    if args.full_step:
        print("full step: plan + conv compaction + verify + commit kernels")
        print(
            "immediate: verify + commit plan + conv + aligned commits (main"
            " + boundary); deferred: replay plan + conv + fused verify +"
            f" commit plan + defer, {args.crossings} crossing rows"
        )
    elif args.aligned:
        print(
            "immediate commit: serving (block-table) form, boundary launch"
            f" always fires, {args.crossings} crossing rows"
        )
    elif args.crossings:
        raise SystemExit("--crossings needs --aligned")
    print(f"timing: torch_npu.profiler kernel durations (traces in {TRACE_ROOT}/)")
    print(
        f"{args.pairs} ABBA pairs ({2 * args.pairs} executions per path),"
        f" {args.settle:.1f}s settle per case"
    )
    shapes = (
        SHAPES
        if args.batch is None
        else [(args.batch, *shape[1:]) for shape in SHAPES]
    )
    rows = []
    for shape in shapes:
        for rate in RATE_LEVELS:
            pattern = RATE_PATTERN.format(rate=rate)
            label = f"{shape_label(shape)} {pattern}"
            if args.filter and args.filter not in label:
                continue
            stats = measure_case(args, shape, pattern)
            imm, deferred = stats["immediate"], stats["deferred"]
            reduction = (imm[2] - deferred[2]) / imm[2] * 100
            rows.append((shape_label(shape), pattern, imm, deferred, reduction))
            print(
                f"{label}: immediate total {imm[2]:.2f} µs |"
                f" deferred total {deferred[2]:.2f} µs |"
                f" reduction {reduction:.2f}%",
                flush=True,
            )
    if args.full_step:
        print(
            "| B / L / H / Q | Acceptance | immediate verify / layer"
            " | deferred verify / layer | immediate prep | immediate commit"
            " | boundary launch | deferred prep | deferred commit"
            " | immediate total | deferred total | Total reduction |"
        )
        print("|---|---|" + "---:|" * 10)
        for label, pattern, imm, deferred, reduction in rows:
            imm_parts, deferred_parts = imm[3], deferred[3]
            imm_prep = imm_parts[0] + imm_parts[1]
            imm_commit = imm_parts[2] + imm_parts[3]
            deferred_prep = (
                deferred_parts[0] + deferred_parts[1] + deferred_parts[2]
            )
            print(
                f"| {label} | {pattern} | {imm[0]:.2f} | {deferred[0]:.2f}"
                f" | {imm_prep:.2f} | {imm_commit:.2f} | {imm_parts[3]:.2f}"
                f" | {deferred_prep:.2f} | {deferred_parts[3]:.2f}"
                f" | {imm[2]:.2f} | {deferred[2]:.2f} | {reduction:.2f}% |"
            )
        return
    header = (
        "| B / L / H / Q | Acceptance | immediate verify / layer"
        " | deferred verify / layer | immediate commit"
    )
    if args.aligned:
        header += " | boundary launch"
    header += (
        " | deferred commit | immediate total | deferred total"
        " | Total reduction |"
    )
    print(header)
    print("|---|---|" + "---:|" * (8 if args.aligned else 7))
    for label, pattern, imm, deferred, reduction in rows:
        cells = (
            f"| {label} | {pattern} | {imm[0]:.2f} | {deferred[0]:.2f}"
            f" | {imm[1]:.2f}"
        )
        if args.aligned:
            cells += f" | {imm[3][1]:.2f}"
        cells += (
            f" | {deferred[1]:.2f} | {imm[2]:.2f} | {deferred[2]:.2f}"
            f" | {reduction:.2f}% |"
        )
        print(cells)


if __name__ == "__main__":
    main()
