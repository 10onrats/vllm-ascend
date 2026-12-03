# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused-replay vs separate-commit RecoverSSM verify device-kernel latency.

Operator-level A/B of the one change under test - the verify kernel's fused
replay - with both paths taken from this checkout's operators:

* ``immediate``: a plain verify per layer plus the per-step state commit
  (the commit kernel folds the accepted records into the checkpoint).
* ``deferred``: a fused-replay verify per layer only. It folds the previous
  step's accepted records in-kernel (``replay_commit_lens``); the acceptance
  count lives in a host tensor, so deferring costs no kernel at all.

Protocol (from the PR #22516 description, "device kernel performance"),
mirroring ``benchmarks/benchmark_kda_recoverssm_graph.py``:

* Each case runs ``2 * --pairs`` executions per path in order-balanced ABBA
  pairs, so ordering cannot bias the medians.
* Before timing, each case settles the card with sustained steps for
  ``--settle`` seconds, so the frequency governor reaches steady state.
* Durations are the pure device execution times of the kernels, read from
  the ``kernel_details.csv`` that ``torch_npu.profiler`` (Level0) exports
  for the run - the same number ``msprof`` shows. Host dispatch and
  launch-queue gaps cannot enter the timing. Traces land under
  ``npu_profile_trace``.
* Timing excludes the commit plan and the conv compaction: the immediate
  commit's plan/conv wrapper kernels are no-op'd after warmup (their lens
  tensors keep the warmup values), so the table compares the verify and
  the fold kernels themselves.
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
    # Deferred-only: per-request record slots and the replay lens (the
    # previous step's acceptance counts; a host tensor, so deferring costs
    # no kernel).
    record_rows: torch.Tensor | None = None
    replay_lens: torch.Tensor | None = None

    def launch_verify_layer(self, layer) -> None:
        kwargs = {}
        if self.label == "deferred":
            kwargs = dict(
                record_indices=self.record_rows,
                replay_commit_lens=self.replay_lens,
            )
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
            **kwargs,
        )

    def launch_verify(self) -> None:
        for layer in self.layers:
            self.launch_verify_layer(layer)

    def commit(self) -> None:
        # The immediate path folds the accepted records in the commit
        # kernel; the deferred path folded them inside its verify calls,
        # and its acceptance counts live in replay_lens already.
        if self.label == "immediate":
            self.context.commit(
                self.counts, self.indices, self.starts
            )

    def step(self) -> None:
        """One engine step (warmup only): verify, then commit."""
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
        # Identity slots (this bench keeps every request at its batch row)
        # and the steady-state replay: the previous step's acceptance counts.
        case.record_rows = torch.arange(batch, dtype=torch.int32, device=device)
        case.replay_lens = counts.clamp(0, spec_query_len)
    return case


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


def _step_kernels(label: str, num_layers: int) -> list[str]:
    """The kernel-name marks one execution launches, in order.

    The immediate execution is L verify calls plus the commit fold; the
    deferred execution is only its L fused-replay verify calls (deferring
    the acceptance counts costs no kernel).
    """
    marks = [VERIFY_MARK] * num_layers
    if label == "immediate":
        marks += [COMMIT_MARK]
    return marks


def _assign_rows(
    rows: list[tuple[str, float, float]],
    sequence: list[str],
    num_layers: int,
) -> dict[str, list]:
    """Walk the trace in execution order, per the step's kernel template."""
    records = {label: [] for label in ("immediate", "deferred")}
    position = 0
    for label in sequence:
        verify, parts = [], []
        for mark in _step_kernels(label, num_layers):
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

    def queue_execution(case: Case) -> None:
        case.reset_state()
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
    with profile(
        activities=[ProfilerActivity.NPU],
        on_trace_ready=tensorboard_trace_handler(TRACE_ROOT),
        **_profiler_options(),
    ), skipped_kernels(recoverssm_module, PLAN_KERNELS):
        for label in sequence:
            queue_execution(by_label[label])
        torch.npu.synchronize()
    rows = _new_kernel_rows(TRACE_ROOT, known)
    records = _assign_rows(
        rows,
        sequence,
        num_layers=len(by_label["immediate"].layers),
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
    return parser.parse_args()


def shape_label(shape: tuple) -> str:
    batch, num_layers, heads, _, _, spec_query_len = shape
    return f"{batch} / {num_layers} / {heads} / {spec_query_len}"


def main() -> None:
    args = parse_args()
    if not torch.npu.is_available():
        raise SystemExit("requires an Ascend NPU")
    print(f"operators: {recoverssm_module.__file__}")
    print("immediate: plain verify + per-step state commit")
    print("deferred : fused-replay verify (deferring costs no kernel)")
    print(f"timing: torch_npu.profiler kernel durations (traces in {TRACE_ROOT}/)")
    print(
        f"{args.pairs} ABBA pairs ({2 * args.pairs} executions per path),"
        f" {args.settle:.1f}s settle per case"
    )
    rows = []
    for shape in SHAPES:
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
    print(
        "| B / L / H / Q | Acceptance | immediate verify / layer"
        " | deferred verify / layer | immediate commit"
        " | deferred extra | immediate total | deferred total"
        " | Total reduction |"
    )
    print("|---|---|" + "---:|" * 7)
    for label, pattern, imm, deferred, reduction in rows:
        cells = (
            f"| {label} | {pattern} | {imm[0]:.2f} | {deferred[0]:.2f}"
            f" | {imm[1]:.2f} | {deferred[1]:.2f}"
            f" | {imm[2]:.2f} | {deferred[2]:.2f} | {reduction:.2f}% |"
        )
        print(cells)


if __name__ == "__main__":
    main()
