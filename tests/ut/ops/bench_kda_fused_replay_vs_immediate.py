# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused-replay vs separate-commit RecoverSSM verify device-kernel latency.

Operator-level A/B of the deferred-replay mechanism, both sides driving the
serving code path from this checkout:

* ``immediate``: an unstaged verify per layer plus the per-step state commit
  (the commit kernel folds the accepted records into the checkpoint).
* ``deferred`` (the shipped gate): the staged path - the verify wrapper
  injects the context's plan and folds the previous step's accepted records
  in-kernel, and the per-row bound decides which rows defer and which fold
  on the spot. The batch threshold is pinned to 0 for the run; the
  immediate side never stages, so the pin cannot reach it.
* ``unbounded`` (pure deferred): the same staged path with the per-row bound
  disabled, so every row defers - the extreme the shipped gate is compared
  against.

Protocol (from the PR #22516 description, "device kernel performance"),
mirroring ``benchmarks/benchmark_kda_recoverssm_graph.py``:

* Each path runs ``2 * --pairs`` executions per case in an order-balanced
  mirror, so ordering cannot bias the medians.
* Before timing, each case settles the card with sustained steps for
  ``--settle`` seconds, so the frequency governor reaches steady state.
* Durations are the pure device execution times of the kernels, read from
  the ``kernel_details.csv`` that ``torch_npu.profiler`` (Level0) exports
  for the run - the same number ``msprof`` shows. Host dispatch and
  launch-queue gaps cannot enter the timing. Traces land under
  ``npu_profile_trace``.
* Timing excludes the commit plan and the conv compaction: both sides'
  plan/conv wrapper kernels are no-op'd after warmup (their lens tensors
  keep the warmup values; the deferred side restores its lens before the
  gate masks them, so the pending accounting stays in steady state), so
  the table compares the verify and the fold kernels themselves.
* Verify is the median of the per-execution mean over the L layer calls,
  the commit runs once across the layers, and the total is the median of
  each execution's sum of L verify calls plus its non-verify kernels.
* ``rate r``: the batch's mean acceptance rate is r, stepping 0.2 from 0.2
  to 1.0 (the accepted tokens spread across requests as evenly as
  possible, consecutive rows differing by one). K=V=128 throughout.
* Both paths enable the A5 vector records: the verify kernel stores the
  bfloat16 decay and normalized-key records that the fused replay and the
  commit promote to FP32 instead of recomputing the per-token gate.

The deferred path runs in steady state (every verify replays the previous
step's accepted counts), which is what the engine does between flushes.

Two grids: the default walks the fixed serving shapes across acceptance
rates; ``--scan`` sweeps one axis at a time (``--axes``, default
``batch,heads,q,rate``; ``q`` is the speculative window, 1 + MTP steps)
over its ``--ranges`` spec around the ``--scan-shape B,L,H,K,V,Q``
baseline, one curve per ``--scan-rate`` (per ``--rate-batches`` on the
rate axis). Points land in ``kda_scan.csv`` and, when matplotlib is
available, two figures: ``kda_scan.png`` (one subplot per axis, the total
step-time reduction on the y axis) and ``kda_scan_work.png`` (three
composite panels, one color per rate and one marker per swept axis:
``B*L*H`` - the same-sign grid depth, whose batch/heads/layers collapse
validates it; ``Q`` alone - the inverse per-token fold-efficiency law;
and ``B*L*H/Q`` - the division that flips Q's sign, a free scaling law
if it collapses); the summary reports each curve's break-even (where the
deferred side stops losing) and the best point.

``--grid Q1,Q2,...`` stratifies instead of sweeping: one facet per Q
value, each facet a batch sweep over ``B`` (``L`` and ``H`` fixed, noted
in the panel titles) with one curve per ``--scan-rate``, plus the
break-even batch per (Q, rate) - how the threshold moves with the MTP
window.

Run under ``ASCEND_RT_VISIBLE_DEVICES`` to pick the card (device npu:0).
"""

import argparse
import contextlib
import csv
import gc
import os
import statistics
import time
from dataclasses import dataclass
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
# The wrapper functions the commit context calls; their kernels live in the
# mamba modules, so the plan/conv are no-op'd by patching these entry points.
PLAN_KERNELS = ("prepare_commit_plan", "compact_conv_state")
TRACE_ROOT = "npu_profile_trace"
TRACE_CSVS = ("kernel_details.csv", "op_summary.csv")
# Name fragments identifying the measured kernels in the trace CSVs.
VERIFY_MARK = "recoverssm_verify"
COMMIT_MARK = "commit_kda_state"
PLAN_COMMIT_MARK = "prepare_commit_plan"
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
# produces are gone). The 0.0 row never executes the fold (all lens zero)
# but compiles it in, so it separates the fold's compile-time cost (UB
# pressure, spills) from its execution cost.
RATE_LEVELS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
RATE_PATTERN = "rate {rate:.1f}"


def acceptance_counts(pattern: str, batch: int, spec_query_len: int) -> list[int]:
    prefix, _, tail = pattern.partition(" ")
    if prefix != "rate" or not tail:
        raise ValueError(f"unknown acceptance pattern: {pattern}")
    total = round(float(tail) * spec_query_len * batch)
    base, extra = divmod(total, batch)
    # Spread the total as evenly as possible: rows differ by one token.
    return [base + 1] * extra + [base] * (batch - extra)


@contextlib.contextmanager
def _unbounded_deferral():
    """Defer every row: the pure-deferred extreme, with the per-row bound
    that the shipped gate applies taken out of the picture."""
    saved = recoverssm_module._DEFERRED_MAX_COMMIT_LEN
    recoverssm_module._DEFERRED_MAX_COMMIT_LEN = 1 << 30
    try:
        yield
    finally:
        recoverssm_module._DEFERRED_MAX_COMMIT_LEN = saved


@dataclass
class Case:
    label: str
    batch: int
    layers: list
    context: Any
    starts: torch.Tensor
    indices: torch.Tensor
    counts: torch.Tensor
    outputs: list
    resets: list

    def stage(self) -> None:
        if self.label != "immediate":
            # Identity slots, exactly what a pure speculative decode step
            # stages; the counts the previous commit deferred are the replay
            # lens the wrapper injects at the verify below.
            self.context.stage_replay(self.batch, None, self.indices, None)

    def launch_verify_layer(self, layer) -> None:
        # No plan arguments, exactly as the model calls it: the wrapper
        # injects the staged buffers on the deferred side, and an unstaged
        # context (the immediate side) stays on the stock kernel.
        records = layer.recoverssm_records
        kda_recoverssm_verify(
            *layer.verify_inputs,
            layer.gate_lower_bound,
            layer.kv_cache[1],
            records.correction,
            records.key_gate,
            self.starts,
            self.indices,
            layer.spec_query_len,
            out=layer.verify_out,
            decay_cache=records.decay_cache,
            normalized_key_cache=records.normalized_key_cache,
        )

    def launch_verify(self) -> None:
        for layer in self.layers:
            self.launch_verify_layer(layer)

    def commit(self) -> None:
        # The deferred gate masks commit_lens in place and the no-op'd plan
        # kernel never rewrites them, so each timed execution restores the
        # lens this step's plan would have written.
        if self.label != "immediate":
            self.context.commit_lens[: self.batch].copy_(self.counts)
        if self.label == "unbounded":
            with _unbounded_deferral():
                self.context.commit(self.counts, self.indices, self.starts)
        else:
            self.context.commit(self.counts, self.indices, self.starts)

    def step(self) -> None:
        """One engine step (warmup only): stage, verify, then commit."""
        self.stage()
        self.launch_verify()
        self.commit()

    def reset_state(self) -> None:
        for layer, (initial_state, initial_conv) in zip(self.layers, self.resets):
            layer.kv_cache[1].copy_(initial_state)
            layer.kv_cache[0].copy_(initial_conv)


def build_case(shape: tuple, pattern: str, label: str) -> Case:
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
        correction.copy_(
            torch.randn(correction.shape, dtype=torch.float32, device=device) * 0.05
        )
        kg = allocate(
            (slots, heads, spec_query_len, 2 * key_dim),
            dtype,
            (wide_stride, spec_query_len * 2 * key_dim, 2 * key_dim, 1),
        )
        # key_gate feeds the commit's decay recomputation; small values keep
        # the recomputed gates in a sane range.
        kg.copy_(torch.randn(kg.shape, dtype=dtype, device=device) * 0.1)
        # A5 vector records the fused replay and the commit consume instead of
        # recomputing the per-token gate; contiguous bfloat16, no page stride.
        decay = torch.empty(
            (slots, heads, spec_query_len, key_dim), dtype=torch.bfloat16, device=device
        )
        # Gates live in (0, 1) so repeated warmup folds shrink the state
        # instead of compounding garbage (torch.empty pages are not zero) into
        # inf - a custom shape once hit non-finite outputs on dirty pages.
        decay.copy_(torch.rand(decay.shape, dtype=dtype, device=device))
        normalized_key = torch.empty_like(decay)
        normalized_key.copy_(
            torch.randn(normalized_key.shape, dtype=dtype, device=device) * 0.05
        )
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
        records = SimpleNamespace(
            correction=correction,
            key_gate=kg,
            decay_cache=decay,
            normalized_key_cache=normalized_key,
        )
        layer = SimpleNamespace(
            kv_cache=(stored_conv, state),
            recoverssm_records=records,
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
    return Case(
        label=label,
        batch=batch,
        layers=layers,
        context=context,
        starts=starts,
        indices=indices,
        counts=counts,
        outputs=outputs,
        resets=resets,
    )


@contextlib.contextmanager
def skipped_kernels(module, names):
    class Skip:
        def __call__(self, *args, **kwargs):
            return None

        def __getitem__(self, grid):
            return self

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
        PLAN_COMMIT_MARK,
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


def _step_kernels(num_layers: int, with_plan: bool = False) -> list[str]:
    """The kernel-name marks one execution launches, in order: L verify
    calls plus the commit (the deferred side's commit launches with every
    fold lens masked to zero). With ``with_plan``, the commit's plan and
    convolution-compaction kernels run for real and are timed too, which
    is what the engine pays per step."""
    marks = [VERIFY_MARK] * num_layers
    if with_plan:
        marks += [PLAN_COMMIT_MARK, CONV_MARK]
    return marks + [COMMIT_MARK]


def _assign_rows(
    rows: list[tuple[str, float, float]],
    sequence: list[str],
    num_layers: int,
    with_plan: bool = False,
) -> dict[str, list]:
    """Walk the trace in execution order, per the step's kernel template."""
    records = {label: [] for label in dict.fromkeys(sequence)}
    position = 0
    for label in sequence:
        verify, parts = [], []
        for mark in _step_kernels(num_layers, with_plan):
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
    cases = (
        build_case(shape, pattern, "immediate"),
        build_case(shape, pattern, "deferred"),
        build_case(shape, pattern, "unbounded"),
    )
    for case in cases:
        # Warmup with the real kernels: sustained steps settle the card's
        # frequency governor before the timed window and write the commit
        # lens the no-op'd plan kernel leaves in place while measuring.
        deadline = time.perf_counter() + args.settle
        while time.perf_counter() < deadline:
            case.step()
        torch.npu.synchronize()
        if not all(torch.isfinite(output).all().item() for output in case.outputs):
            raise RuntimeError(
                f"non-finite verify output for {shape} {pattern} ({case.label})"
            )

    # Read what the gate picked before the profiler resets the cases: the
    # label alone cannot tell a fully deferred step from one where the
    # per-row bound folded every row on the spot.
    modes = {}
    for case in cases:
        case.step()
        torch.npu.synchronize()
        modes[case.label] = _mode_summary(case)

    def queue_execution(case: Case) -> None:
        case.reset_state()
        case.stage()
        case.launch_verify()
        case.commit()

    # Mirrored order: each path runs as often early as late per round, so
    # ordering cannot bias the medians. The kernels land in the trace in
    # exactly this order, which is how rows are attributed to a path.
    sequence = []
    for _ in range(args.pairs):
        sequence += [
            "immediate",
            "deferred",
            "unbounded",
            "unbounded",
            "deferred",
            "immediate",
        ]
    by_label = {case.label: case for case in cases}
    known = _trace_csvs(TRACE_ROOT)
    with profile(
        activities=[ProfilerActivity.NPU],
        on_trace_ready=tensorboard_trace_handler(TRACE_ROOT),
        **_profiler_options(),
    ), skipped_kernels(recoverssm_module, () if args.with_plan else PLAN_KERNELS):
        for label in sequence:
            queue_execution(by_label[label])
        torch.npu.synchronize()
    rows = _new_kernel_rows(TRACE_ROOT, known)
    records = _assign_rows(
        rows,
        sequence,
        num_layers=len(by_label["immediate"].layers),
        with_plan=args.with_plan,
    )
    # Context creation registers them; drop the references so a scan's
    # cases free their caches instead of leaking through the registry.
    recoverssm_module._deferred_replay_contexts.clear()
    del cases
    gc.collect()
    torch.npu.empty_cache()
    return {
        **{label: _medians(entries) for label, entries in records.items()},
        "modes": modes,
    }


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
        "--with-plan",
        action="store_true",
        help="time the commit plan and convolution compaction instead of"
        " no-op'ing them, so the totals match what the engine pays per step",
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help="one-at-a-time sweep over --axes instead of the fixed grid;"
        " writes kda_scan.csv and, with matplotlib, kda_scan.png",
    )
    parser.add_argument(
        "--grid",
        type=str,
        help='comma-separated Q values (e.g. "4,6,8"): one facet per Q,'
        " x=batch (L and H fixed from --scan-shape), one curve per --scan-rate",
    )
    parser.add_argument(
        "--axes",
        type=str,
        default="batch,heads,q,rate",
        help="axes to sweep (batch, heads, q, layers, rate)",
    )
    parser.add_argument(
        "--scan-shape",
        type=str,
        default="32,11,64,128,128,6",
        help="B,L,H,K,V,Q baseline shape for the scan",
    )
    parser.add_argument(
        "--scan-rate",
        type=str,
        default="0.6",
        help="comma-separated curve rates for the non-rate axes",
    )
    parser.add_argument(
        "--rate-batches",
        type=str,
        default="8,32,64",
        help="comma-separated curve batches for the rate axis",
    )
    parser.add_argument(
        "--ranges",
        type=str,
        help='per-axis override: "axis=FROM:TO:STEP" or "axis=V1,V2,..."',
    )
    return parser.parse_args()


def shape_label(shape: tuple) -> str:
    batch, num_layers, heads, _, _, spec_query_len = shape
    return f"{batch} / {num_layers} / {heads} / {spec_query_len}"


def _mode_summary(case: Case) -> str:
    """What the gate picked on a real step, not just the case's label."""
    context = case.context
    batch = case.batch
    # ``replay_pending`` is indexed by request slot (1..batch here), and the
    # commit zeroes the slots it just routed to the next verify.
    pending = context.replay_pending[case.indices]
    deferred_rows = int((pending > 0).sum().item())
    deferred_tokens = int(pending.sum().item())
    folded = context.commit_lens[:batch]
    folded_rows = int((folded > 0).sum().item())
    folded_tokens = int(folded.sum().item())
    step = "deferred" if context.last_commit_deferred else "immediate"
    return (
        f"step {step}, deferred {deferred_rows}/{batch} rows"
        f" ({deferred_tokens} tok), folded now {folded_rows}/{batch} rows"
        f" ({folded_tokens} tok)"
    )


def _run_grid(args: argparse.Namespace) -> None:
    rows = []
    for shape in SHAPES:
        for rate in RATE_LEVELS:
            pattern = RATE_PATTERN.format(rate=rate)
            label = f"{shape_label(shape)} {pattern}"
            if args.filter and args.filter not in label:
                continue
            stats = measure_case(args, shape, pattern)
            imm, actual, pure = (
                stats["immediate"],
                stats["deferred"],
                stats["unbounded"],
            )
            vs_immediate = (imm[2] - actual[2]) / imm[2] * 100
            vs_pure = (pure[2] - actual[2]) / pure[2] * 100
            mode = stats["modes"]["deferred"]
            rows.append(
                (
                    shape_label(shape),
                    pattern,
                    imm,
                    actual,
                    pure,
                    vs_immediate,
                    vs_pure,
                    mode,
                )
            )
            print(
                f"{label}: immediate {imm[2]:.2f} µs | actual {actual[2]:.2f} µs"
                f" ({vs_immediate:+.2f}%) | pure deferred {pure[2]:.2f} µs"
                f" ({vs_pure:+.2f}%) | {mode}",
                flush=True,
            )
    # Three step times per case: the stock pipeline, the shipped gate, and
    # the unbounded deferral it is tuned against. A positive delta means the
    # actual gate is faster than that baseline.
    print(
        "| B / L / H / Q | Acceptance | immediate total | actual total"
        " | pure-deferred total | actual vs immediate"
        " | actual vs pure-deferred | Actual mode (deferred side) |"
    )
    print("|---|---|" + "---:|" * 5 + "---|")
    for label, pattern, imm, actual, pure, vs_immediate, vs_pure, mode in rows:
        cells = (
            f"| {label} | {pattern} | {imm[2]:.2f} | {actual[2]:.2f}"
            f" | {pure[2]:.2f} | {vs_immediate:+.2f}% | {vs_pure:+.2f}%"
            f" | {mode} |"
        )
        print(cells)


# Default FROM:TO:STEP sweeps per axis; --ranges overrides any of them.
SCAN_RANGES = {
    "batch": "4:64:4",
    "heads": "16:64:8",
    "q": "2:10:2",
    "layers": "8:24:4",
    "rate": "0.2:1.0:0.2",
}
AXIS_LABEL = {
    "batch": "batch (B)",
    "heads": "heads (H)",
    "q": "spec window Q (1+MTP)",
    "layers": "layers (L)",
    "rate": "acceptance rate",
}
AXIS_MARK = {
    "batch": "o",
    "heads": "s",
    "q": "^",
    "layers": "D",
    "rate": "v",
}
SCAN_CSV = "kda_scan.csv"
SCAN_PNG = "kda_scan.png"
SCAN_WORK_PNG = "kda_scan_work.png"
Q_GRID_CSV = "kda_q_grid.csv"
Q_GRID_PNG = "kda_q_grid.png"


def _range_values(spec: str, as_float: bool) -> list:
    if "," in spec:
        return [float(part) if as_float else int(part) for part in spec.split(",")]
    parts = spec.split(":")
    if len(parts) == 1:
        return [float(parts[0]) if as_float else int(parts[0])]
    lo, hi, step = parts
    if as_float:
        lo, hi, step = float(lo), float(hi), float(step)
        count = int((hi - lo) / step + 1e-9) + 1
        return [round(lo + index * step, 4) for index in range(count)]
    return list(range(int(lo), int(hi) + 1, int(step)))


def _parse_ranges(spec: str) -> dict[str, str]:
    """Split a --ranges string into axis specs, keeping value lists intact:
    a part without "=" continues the previous axis's value list."""
    parsed: dict[str, str] = {}
    axis = None
    for part in spec.split(","):
        if "=" in part:
            axis, _, value = part.partition("=")
            parsed[axis] = value
        elif axis is not None:
            parsed[axis] += "," + part
    return parsed


@dataclass
class ScanPoint:
    axis: str
    x: float
    curve: str
    rate: float
    work: int
    q: int
    imm: tuple
    deferred: tuple
    reduction: float


def _break_even(points: list[ScanPoint], axis: str, curve: str) -> float | None:
    """The sweep value from which the deferred side stops losing.

    Batch-like axes win from some value UP; the rate axis wins from some
    value DOWN (fewer accepted tokens, less replay work).
    """
    serie = sorted(
        (point for point in points if point.axis == axis and point.curve == curve),
        key=lambda point: point.x,
    )
    order = range(len(serie) - 1, -1, -1) if axis == "rate" else range(len(serie))
    for index in order:
        window = serie[: index + 1] if axis == "rate" else serie[index:]
        if all(point.reduction >= 0 for point in window):
            return serie[index].x
    return None


def _write_csv(points: list[ScanPoint], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "axis",
                "x",
                "curve",
                "rate",
                "work_blh",
                "q",
                "imm_verify_layer_us",
                "deferred_verify_layer_us",
                "imm_commit_us",
                "deferred_commit_us",
                "imm_total_us",
                "deferred_total_us",
                "reduction_pct",
            ]
        )
        for point in points:
            writer.writerow(
                [
                    point.axis,
                    point.x,
                    point.curve,
                    point.rate,
                    point.work,
                    point.q,
                    f"{point.imm[0]:.3f}",
                    f"{point.deferred[0]:.3f}",
                    f"{point.imm[1]:.3f}",
                    f"{point.deferred[1]:.3f}",
                    f"{point.imm[2]:.3f}",
                    f"{point.deferred[2]:.3f}",
                    f"{point.reduction:.3f}",
                ]
            )
    print(f"csv: {path}")


def _plot_scan(points: list[ScanPoint], axes: list, fixed: str, path: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"matplotlib unavailable; every point is in {SCAN_CSV}")
        return
    columns = 2
    rows = (len(axes) + 1) // 2
    figure, plots = plt.subplots(
        rows, columns, figsize=(6.5 * columns, 4.5 * rows), squeeze=False
    )
    for index, axis in enumerate(axes):
        axes_points = [point for point in points if point.axis == axis]
        plot = plots[index // columns][index % columns]
        for curve in sorted({point.curve for point in axes_points}):
            serie = sorted(
                (point for point in axes_points if point.curve == curve),
                key=lambda point: point.x,
            )
            plot.plot(
                [point.x for point in serie],
                [point.reduction for point in serie],
                marker="o",
                label=curve,
            )
        plot.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
        plot.set_xlabel(AXIS_LABEL[axis])
        plot.set_ylabel("total step-time reduction (%)")
        plot.set_title(f"varying {AXIS_LABEL[axis]} ({fixed})")
        plot.grid(alpha=0.3)
        plot.legend()
    for index in range(len(axes), rows * columns):
        plots[index // columns][index % columns].axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"figure: {path}")


def _plot_work(points: list[ScanPoint], path: str) -> None:
    """The composite-axis candidates, one panel each.

    ``B*L*H`` (grid depth): the same-sign factors multiplied - the
    batch/heads/layers points collapsing onto shared curves validates it.
    ``Q`` swept alone: the inverse law of the fused fold's per-token
    efficiency. ``B*L*H/Q``: the division that flips Q's sign, so every
    factor moves the axis monotonically - a collapse here would be a free
    scaling law; two families means the amortization and efficiency laws
    keep different shapes. One color per rate, one marker per swept axis,
    each axis's points connected in x order - overlapping curves are the
    collapse, spread ones the two families."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        print(f"matplotlib unavailable; every point is in {SCAN_CSV}")
        return
    figure, plots = plt.subplots(1, 3, figsize=(16.5, 5.0))
    rates = sorted({round(point.rate, 2) for point in points})
    colors = dict(zip(rates, plt.cm.tab10.colors))

    def draw_points(plot, selection, x_of):
        for axis in AXIS_MARK:
            for rate in rates:
                serie = sorted(
                    (
                        point
                        for point in selection
                        if point.axis == axis and round(point.rate, 2) == rate
                    ),
                    key=lambda point: x_of(point),
                )
                if not serie:
                    continue
                plot.plot(
                    [x_of(point) for point in serie],
                    [point.reduction for point in serie],
                    marker=AXIS_MARK[axis],
                    color=colors[rate],
                    linewidth=1.2,
                )

    grid_points = [point for point in points if point.axis != "q"]
    draw_points(plots[0], grid_points, lambda point: point.work)
    plots[0].set_xlabel("B*L*H (grid depth)")
    plots[0].set_title("same-sign composite")

    q_points = [point for point in points if point.axis == "q"]
    if q_points:
        for rate in rates:
            serie = sorted(
                (point for point in q_points if round(point.rate, 2) == rate),
                key=lambda point: point.x,
            )
            if not serie:
                continue
            plots[1].plot(
                [point.x for point in serie],
                [point.reduction for point in serie],
                marker="o",
                color=colors[rate],
                label=f"rate {rate:g}",
            )
        plots[1].set_xlabel(AXIS_LABEL["q"])
        plots[1].set_title("Q inverse law")
        plots[1].legend(title="acceptance")
    else:
        plots[1].axis("off")

    draw_points(plots[2], points, lambda point: point.work / point.q)
    plots[2].set_xlabel("B*L*H/Q (aspect ratio)")
    plots[2].set_title("division hypothesis")

    for plot in (plots[0], plots[2]):
        plot.set_xscale("log")
    for plot in plots:
        plot.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
        plot.set_ylabel("total step-time reduction (%)")
        plot.grid(alpha=0.3)
    rate_handles = [
        Line2D(
            [],
            [],
            color=colors[rate],
            marker="o",
            linestyle="",
            label=f"rate {rate:g}",
        )
        for rate in rates
    ]
    axis_handles = [
        Line2D(
            [],
            [],
            color="gray",
            marker=AXIS_MARK[axis],
            linestyle="",
            label=AXIS_LABEL[axis],
        )
        for axis in {point.axis for point in points}
    ]
    swept_legend = plots[0].legend(
        handles=axis_handles, title="swept axis", loc="lower left"
    )
    plots[0].add_artist(swept_legend)
    plots[0].legend(handles=rate_handles, title="acceptance", loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"figure: {path}")


def _run_scan(args: argparse.Namespace) -> None:
    shape = [int(part) for part in args.scan_shape.split(",")]
    if len(shape) != 6:
        raise ValueError(f"--scan-shape wants B,L,H,K,V,Q, got {args.scan_shape!r}")
    fixed = f"L={shape[1]} H={shape[2]} Q={shape[5]}, B={shape[0]} unless swept"
    rates = [float(rate) for rate in args.scan_rate.split(",")]
    rate_batches = [int(value) for value in args.rate_batches.split(",")]
    ranges = dict(SCAN_RANGES)
    for axis, value in _parse_ranges(args.ranges or "").items():
        if axis not in ranges:
            raise ValueError(f"unknown axis {axis!r}; want one of {sorted(ranges)}")
        ranges[axis] = value
    axes = [axis.strip() for axis in args.axes.split(",")]
    for axis in axes:
        if axis not in ranges:
            raise ValueError(f"unknown axis {axis!r}; want one of {sorted(ranges)}")

    points: list[ScanPoint] = []
    for axis in axes:
        values = _range_values(ranges[axis], axis == "rate")
        curves = rate_batches if axis == "rate" else rates
        for curve in curves:
            for value in values:
                swept = list(shape)
                rate = curve
                if axis == "rate":
                    swept[0], rate = curve, value
                else:
                    swept[{"batch": 0, "layers": 1, "heads": 2, "q": 5}[axis]] = value
                pattern = RATE_PATTERN.format(rate=rate)
                stats = measure_case(args, tuple(swept), pattern)
                imm, deferred = stats["immediate"], stats["deferred"]
                reduction = (imm[2] - deferred[2]) / imm[2] * 100
                label = f"batch {curve}" if axis == "rate" else f"rate {curve:.1f}"
                points.append(
                    ScanPoint(
                        axis,
                        value,
                        label,
                        rate,
                        swept[0] * swept[1] * swept[2],
                        swept[5],
                        imm,
                        deferred,
                        reduction,
                    )
                )
                print(
                    f"{axis} {value} ({label}): immediate total {imm[2]:.2f} µs |"
                    f" deferred total {deferred[2]:.2f} µs |"
                    f" reduction {reduction:.2f}% | {stats['modes']['deferred']}",
                    flush=True,
                )
    _write_csv(points, SCAN_CSV)
    _plot_scan(points, axes, fixed, SCAN_PNG)
    _plot_work(points, SCAN_WORK_PNG)

    print("break-even per curve (where the deferred side stops losing):")
    for axis in axes:
        for curve in sorted({point.curve for point in points if point.axis == axis}):
            edge = _break_even(points, axis, curve)
            direction = "up to" if axis == "rate" else "from"
            hint = f"{direction} {axis} {edge}" if edge is not None else "never wins"
            print(f"  {axis} / {curve}: {hint}")
    best = max(points, key=lambda point: point.reduction)
    saved = best.imm[2] - best.deferred[2]
    print(
        f"best: {best.axis}={best.x} {best.curve}, reduction {best.reduction:.2f}%"
        f" ({saved:.2f} µs/step)"
    )


def _run_q_grid(args: argparse.Namespace) -> None:
    """One facet per Q: a batch sweep over B (L and H fixed), one curve per
    rate."""
    shape = [int(part) for part in args.scan_shape.split(",")]
    if len(shape) != 6:
        raise ValueError(f"--scan-shape wants B,L,H,K,V,Q, got {args.scan_shape!r}")
    fixed = f"L={shape[1]} H={shape[2]}"
    qs = [int(value) for value in args.grid.split(",")]
    rates = [float(rate) for rate in args.scan_rate.split(",")]
    batch_values = _range_values(SCAN_RANGES["batch"], False)
    for axis, value in _parse_ranges(args.ranges or "").items():
        if axis == "batch":
            batch_values = _range_values(value, False)
    points: list[ScanPoint] = []
    for q in qs:
        for rate in rates:
            for batch in batch_values:
                swept = (batch, shape[1], shape[2], shape[3], shape[4], q)
                pattern = RATE_PATTERN.format(rate=rate)
                stats = measure_case(args, swept, pattern)
                imm, deferred = stats["immediate"], stats["deferred"]
                reduction = (imm[2] - deferred[2]) / imm[2] * 100
                label = f"rate {rate:.1f}"
                points.append(
                    ScanPoint(
                        "batch",
                        batch,
                        label,
                        rate,
                        batch * shape[1] * shape[2],
                        q,
                        imm,
                        deferred,
                        reduction,
                    )
                )
                print(
                    f"Q {q} batch {batch} ({label}): immediate total {imm[2]:.2f} µs |"
                    f" deferred total {deferred[2]:.2f} µs |"
                    f" reduction {reduction:.2f}% | {stats['modes']['deferred']}",
                    flush=True,
                )
    _write_csv(points, Q_GRID_CSV)
    _plot_q_grid(points, qs, fixed, Q_GRID_PNG)
    print("break-even batch per (Q, rate):")
    for q in qs:
        for rate in rates:
            serie = sorted(
                (
                    point
                    for point in points
                    if point.q == q and round(point.rate, 2) == round(rate, 2)
                ),
                key=lambda point: point.x,
            )
            edge = next(
                (
                    serie[index].x
                    for index in range(len(serie))
                    if all(point.reduction >= 0 for point in serie[index:])
                ),
                None,
            )
            hint = f"from batch {edge}" if edge is not None else "never wins"
            print(f"  Q {q} / rate {rate:g}: {hint}")


def _plot_q_grid(points: list[ScanPoint], qs: list, fixed: str, path: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"matplotlib unavailable; every point is in {Q_GRID_CSV}")
        return
    figure, plots = plt.subplots(
        1, len(qs), figsize=(5.0 * len(qs), 4.5), squeeze=False
    )
    for index, q in enumerate(qs):
        plot = plots[0][index]
        facet = [point for point in points if point.q == q]
        for curve in sorted({point.curve for point in facet}):
            serie = sorted(
                (point for point in facet if point.curve == curve),
                key=lambda point: point.x,
            )
            plot.plot(
                [point.x for point in serie],
                [point.reduction for point in serie],
                marker="o",
                label=curve,
            )
        plot.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
        plot.set_xscale("log")
        batches = sorted({point.x for point in facet})
        plot.set_xticks(batches)
        plot.set_xticklabels([str(int(batch)) for batch in batches])
        plot.minorticks_off()
        plot.set_xlabel("batch (B)")
        plot.set_ylabel("total step-time reduction (%)")
        plot.set_title(f"Q={q} (1+MTP), {fixed}")
        plot.grid(alpha=0.3)
        plot.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"figure: {path}")


def main() -> None:
    args = parse_args()
    if not torch.npu.is_available():
        raise SystemExit("requires an Ascend NPU")
    print(f"operators: {recoverssm_module.__file__}")
    print("immediate     : stock verify (never staged) + full state commit")
    print("actual        : staged fused-replay verify + per-row bound (the gate as shipped)")
    print("pure deferred : staged fused-replay verify + every row deferred (bound off)")
    print(f"timing: torch_npu.profiler kernel durations (traces in {TRACE_ROOT}/)")
    print(
        f"{args.pairs} mirrored rounds ({2 * args.pairs} executions per path),"
        f" {args.settle:.1f}s settle per case"
    )
    # Both staged sides always defer; the immediate side never stages, so the
    # pin cannot reach it.
    saved_threshold = recoverssm_module._DEFERRED_REPLAY_BATCH_THRESHOLD
    recoverssm_module._DEFERRED_REPLAY_BATCH_THRESHOLD = 0
    try:
        if args.grid:
            _run_q_grid(args)
        elif args.scan:
            _run_scan(args)
        else:
            _run_grid(args)
    finally:
        recoverssm_module._DEFERRED_REPLAY_BATCH_THRESHOLD = saved_threshold


if __name__ == "__main__":
    main()
