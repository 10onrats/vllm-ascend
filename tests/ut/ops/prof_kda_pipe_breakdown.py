# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-kernel MTE2/MTE3/Vector/Cube pipe breakdown of the RecoverSSM kernels.

Companion to ``bench_kda_fused_replay_vs_immediate.py``: the same case
construction and execution (plan/conv wrapper kernels no-op'd after warmup),
but the profile runs with ``aic_metrics=PipeUtilization`` so the
``op_summary.csv`` torch_npu exports carries per-op pipe utilization ratios.
Pipe time is derived as ratio x duration - CANN reports utilization, not
per-pipe time - and the pipes overlap, so the shares can sum past 100
percent.

Each path runs its own profile session, so rows are attributed by session
rather than execution order; every execution is the full L-layer verify
(the immediate path adds its commit kernel). With both paths profiled, the
delta row attributes the fused replay's extra verify time to pipes.

Run under ``ASCEND_RT_VISIBLE_DEVICES`` to pick the card::

    ASCEND_RT_VISIBLE_DEVICES=3 python tests/ut/ops/prof_kda_pipe_breakdown.py \
        --filter "12 / 11 / 64" --rates 0.2,1.0

Reading the table: MTE2 is the load pipe (records, q/k/v, the state read),
MTE3 the store pipe (the in-place state write-back, the record stores),
Vector the arithmetic, Cube the matrix unit. The delta row's split says
which pipe the fold tax lands on - MTE2 climbing means the record load
chain, Vector the fold's arithmetic, MTE3 the state store.
"""

import argparse
import csv
import gc
import os
import time

import torch
import torch_npu  # noqa: F401
from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler

from bench_kda_fused_replay_vs_immediate import (
    PLAN_KERNELS,
    RATE_PATTERN,
    SERVING_PAGE_STRIDE,
    SHAPES,
    TRACE_ROOT,
    build_case,
    shape_label,
    skipped_kernels,
)
import vllm_ascend.ops.triton.kda.recoverssm as recoverssm_module

# Kernel-name fragments the table reports; also the row filter.
PIPE_MARKS = ("recoverssm_verify", "commit_kda_state")
# Pipes in column order; each gets a time column and a share column.
PIPES = ("mte2", "mte3", "vector", "cube", "scalar")
_TRACED_KINDS: set = set()


def _file_kind(path: str) -> str:
    base = os.path.basename(path)
    return "op_summary" if base.startswith("op_summary") else "kernel_details"


def _trace_picked(path: str, picked: dict) -> None:
    """Print the parser's current pipe-column choices, once per file kind."""
    kind = _file_kind(path) + ":picked"
    if kind in _TRACED_KINDS:
        return
    _TRACED_KINDS.add(kind)
    print(f"  [trace] {_file_kind(path)} picked: {picked}")


def _pipe_profiler_options() -> dict:
    """PipeUtilization ratios in the op summary, where torch_npu has it.

    Level0 silently drops aic metrics - the on-device warning says
    "reset aic metrics to None" - so the pipe run needs Level1.
    """
    try:
        from torch_npu.profiler import AiCMetrics, ProfilerLevel, _ExperimentalConfig

        return {
            "experimental_config": _ExperimentalConfig(
                profiler_level=ProfilerLevel.Level1,
                aic_metrics=AiCMetrics.PipeUtilization,
            )
        }
    except (ImportError, AttributeError, TypeError, ValueError):
        return {}


def _metric_csvs(root: str) -> set[str]:
    """Every op-summary / kernel-details CSV under the trace root.

    Unlike the bench's exact-name scan, prefix matching also catches the
    numbered spellings some CANN versions write (op_summary_1_1.csv).
    """
    found = set()
    for dirpath, _, names in os.walk(root):
        for name in names:
            base = name.lower()
            if base.endswith(".csv") and (
                base.startswith("op_summary") or base.startswith("kernel_details")
            ):
                found.add(os.path.join(dirpath, name))
    return found


def _populated_cells(marked: list, col: int) -> int:
    """How many marked rows carry a nonzero value in this column."""
    hits = 0
    for record in marked:
        if len(record) > col:
            try:
                if float(record[col]) != 0.0:
                    hits += 1
            except ValueError:
                pass
    return hits


def _read_pipe_rows(path: str) -> tuple[list, tuple, bool]:
    """(mark, duration us, {pipe: busy fraction}) rows, found pipes, live.

    Header spellings differ across CANN versions, so the name column is
    found by the data it carries (the same trick as the bench) and pipe
    columns by substring. A metric can arrive as several columns - a
    time column beside a ratio column, an AI-cube column beside a
    vector-core one - and CANN populates only the ones the op actually
    used, so the candidate with live values wins over any naming
    preference, with ratios preferred over times because a time column
    can measure core occupancy rather than pipe busy time. The column's
    name fixes its semantics: a time column holds the pipe's busy
    microseconds (carried as a fraction of the row's duration), a ratio
    column holds utilization, percent or fraction, told apart by any
    value past 1.5.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        records = list(csv.reader(handle))
    if len(records) < 2:
        return [], (), False
    lower = [column.strip().lower() for column in records[0]]
    name_col = None
    for col in range(len(records[0])):
        if any(
            len(record) > col and any(mark in record[col] for mark in PIPE_MARKS)
            for record in records[1:]
        ):
            name_col = col
            break
    if name_col is None:
        return [], (), False
    duration_col = next(
        (col for col, name in enumerate(lower) if "duration" in name), None
    )
    if duration_col is None:
        return [], (), False
    marked = [
        record
        for record in records[1:]
        if len(record) > name_col and any(mark in record[name_col] for mark in PIPE_MARKS)
    ]
    if not marked:
        return [], (), False
    # aiv_time is the whole vector core's occupancy - it tracks the op
    # duration exactly, even for a near-idle kernel - while aiv_vec is
    # the compute pipe this table wants; the bare "aiv" alias would
    # match the occupancy column, so it stays out of the vector search.
    aliases = {
        "mte2": ("mte2",),
        "mte3": ("mte3",),
        "vector": ("aiv_vec", "vector", "vec"),
        "cube": ("cube",),
        "scalar": ("scalar",),
    }
    pipe_cols = {}
    for pipe, names in aliases.items():
        candidates = [
            col
            for col, name in enumerate(lower)
            if any(alias in name for alias in names)
        ]
        if not candidates:
            continue
        live = [col for col in candidates if _populated_cells(marked, col) > 0]
        pool = live or candidates
        # Prefer the ratio column: it is the utilization msprof reports,
        # while a time column can measure core occupancy instead of the
        # pipe's busy time - the on-device "Vector" time column tracked
        # the op duration exactly, even for a near-idle kernel.
        preferred = next(
            (
                col
                for col in pool
                if "ratio" in lower[col] or "utilization" in lower[col]
            ),
            None,
        )
        if preferred is None:
            preferred = next((col for col in pool if "time" in lower[col]), pool[0])
        pipe_cols[pipe] = preferred
    if not pipe_cols:
        return [], (), False
    is_time = {
        pipe: "time" in lower[col] or "duration" in lower[col]
        for pipe, col in pipe_cols.items()
    }
    scales = {pipe: 1.0 for pipe in pipe_cols if not is_time[pipe]}
    for pipe, col in pipe_cols.items():
        if is_time[pipe]:
            continue
        for record in marked:
            if len(record) <= col:
                continue
            try:
                value = float(record[col])
            except ValueError:
                continue
            if value > 1.5:
                scales[pipe] = 0.01
                break
    rows = []
    for record in marked:
        if len(record) <= max(name_col, duration_col):
            continue
        mark = next((mark for mark in PIPE_MARKS if mark in record[name_col]), None)
        if mark is None:
            continue
        try:
            duration = float(record[duration_col])
        except ValueError:
            continue
        pipes = {}
        for pipe, col in pipe_cols.items():
            try:
                value = float(record[col])
            except (ValueError, IndexError):
                pipes[pipe] = 0.0
                continue
            # A time column already holds the pipe's busy microseconds
            # (the on-device op summary writes "Vector Time" values that
            # match the op duration, which no ratio can); carry the busy
            # fraction so the aggregation scales it per row.
            if is_time[pipe]:
                pipes[pipe] = value / duration if duration > 0 else 0.0
            else:
                pipes[pipe] = value * scales.get(pipe, 1.0)
        rows.append((mark, duration, pipes))
    found = tuple(pipe for pipe in PIPES if pipe in pipe_cols)
    live = any(any(value != 0.0 for value in ratios.values()) for _, _, ratios in rows)
    _trace_picked(path, {pipe: records[0][col].strip() for pipe, col in pipe_cols.items()})
    return rows, found, live


def _first_header(paths: list) -> str:
    """The header of the first readable CSV, for error diagnostics."""
    for path in paths:
        with open(path, newline="", encoding="utf-8") as handle:
            try:
                return str(next(csv.reader(handle)))
            except StopIteration:
                continue
    return "<unreadable>"


def _dump_zero_diagnosis(paths: list) -> None:
    """Print a header and a sample kernel row when every ratio parses as 0.

    The likely cause is a column-domain mismatch (vector-core metrics
    under a spelling this parser does not know); the header is the
    fastest way to the next adaptation.
    """
    for path in sorted(paths):
        with open(path, newline="", encoding="utf-8") as handle:
            records = list(csv.reader(handle))
        if len(records) < 2:
            continue
        print(f"  [diagnostic] {os.path.basename(path)} header: {records[0]}")
        for record in records[1:]:
            if any(mark in cell for cell in record for mark in PIPE_MARKS):
                print(f"  [diagnostic] sample row: {record}")
                break
        return


def _aggregate(paths: list) -> tuple[dict, tuple]:
    """Per-mark mean duration and pipe times over one file per directory.

    op_summary and kernel_details list the same kernels, so aggregating
    both would count every kernel twice; the file whose ratios carry
    live values wins the directory, and files without pipe columns
    contribute nothing.
    """
    by_dir: dict[str, list] = {}
    for path in sorted(paths):
        rows, pipes, live = _read_pipe_rows(path)
        by_dir.setdefault(os.path.dirname(path), []).append((rows, pipes, live))
    entries: dict[str, list] = {}
    found: set = set()
    for files in by_dir.values():
        rows, pipes, _ = next(
            (item for item in files if item[2]),
            files[0],
        )
        if not pipes:
            continue
        found.update(pipes)
        for mark, duration, ratios in rows:
            entries.setdefault(mark, []).append((duration, ratios))
    summary = {}
    for mark, samples in entries.items():
        count = len(samples)
        total = sum(duration for duration, _ in samples)
        pipe_us = {pipe: 0.0 for pipe in PIPES}
        for duration, ratios in samples:
            for pipe in PIPES:
                pipe_us[pipe] += duration * ratios.get(pipe, 0.0)
        summary[mark] = {
            "count": count,
            "duration_us": total / count,
            "pipe_us": {pipe: value / count for pipe, value in pipe_us.items()},
            "pipe_pct": {pipe: value / total * 100 for pipe, value in pipe_us.items()},
        }
    return summary, tuple(pipe for pipe in PIPES if pipe in found)


@torch.inference_mode()
def profile_case(args: argparse.Namespace, shape: tuple, pattern: str, label: str):
    """One profile session for one path; rows belong to it alone."""
    case = build_case(shape, pattern, label)
    deadline = time.perf_counter() + args.settle
    while time.perf_counter() < deadline:
        case.step()
    torch.npu.synchronize()
    if not all(torch.isfinite(output).all().item() for output in case.outputs):
        raise RuntimeError(f"non-finite verify output for {shape} {pattern} ({label})")
    # Force the requested path for the whole window. The deferred side is
    # pinned below the batch threshold and staged before every verify and
    # commit; commit() clears replay_staged, so a single stage would let
    # every later round fall back to the stock path. The immediate side is
    # never staged, so its commit folds in full.
    forced_deferred = label == "deferred"
    saved_threshold = recoverssm_module._DEFERRED_REPLAY_BATCH_THRESHOLD
    if forced_deferred:
        recoverssm_module._DEFERRED_REPLAY_BATCH_THRESHOLD = 0
        # The warmup's last commit left this step's acceptance in
        # replay_pending; stage() turns it into the replay lens. Clearing the
        # pending counts here would stage an empty replay, which gates the
        # commit without folding anything and reports a fake saving.
        case.stage()
    known = _metric_csvs(TRACE_ROOT)
    try:
        with profile(
            activities=[ProfilerActivity.NPU],
            on_trace_ready=tensorboard_trace_handler(TRACE_ROOT),
            **_pipe_profiler_options(),
        ), skipped_kernels(recoverssm_module, PLAN_KERNELS):
            for _ in range(args.executions):
                case.reset_state()
                if forced_deferred:
                    case.stage()
                case.launch_verify()
                case.commit()
            torch.npu.synchronize()
    finally:
        recoverssm_module._DEFERRED_REPLAY_BATCH_THRESHOLD = saved_threshold
    fresh = sorted(_metric_csvs(TRACE_ROOT) - known)
    if not fresh:
        raise RuntimeError(
            f"no fresh metric CSV under {TRACE_ROOT!r};"
            " check that profiling (MSPTI) is available on this system"
        )
    summary, pipes = _aggregate(fresh)
    if not summary or not pipes:
        raise RuntimeError(
            "no pipe-ratio rows in the fresh trace CSVs"
            f" ({[os.path.basename(path) for path in fresh]});"
            " check this torch_npu's aic_metrics / profiler level support."
            f" First header: {_first_header(fresh)}"
        )
    if all(
        value <= 0.0
        for stats in summary.values()
        for value in stats["pipe_us"].values()
    ):
        _dump_zero_diagnosis(fresh)
    del case
    gc.collect()
    torch.npu.empty_cache()
    return summary, pipes


def _step_total(summary: dict, num_layers: int) -> float | None:
    """Per-step wall total: L verify kernels plus the one commit, if any."""
    verify = summary.get(PIPE_MARKS[0])
    if verify is None:
        return None
    total = verify["duration_us"] * num_layers
    commit = summary.get(PIPE_MARKS[1])
    if commit is not None:
        total += commit["duration_us"]
    return total


def _print_block(label: str, summary: dict, pipes: tuple, num_layers: int) -> None:
    print(f"-- {label} --")
    header = f"  {'kernel':<18} {'n':>4} {'us/inst':>11}"
    for pipe in pipes:
        name = pipe.upper()
        header += f" {name + ' us':>9} {name + ' %':>7}"
    print(header)
    for mark in PIPE_MARKS:
        stats = summary.get(mark)
        if stats is None:
            continue
        row = f"  {mark:<18} {stats['count']:>4} {stats['duration_us']:>11.2f}"
        for pipe in pipes:
            row += f" {stats['pipe_us'][pipe]:>9.2f} {stats['pipe_pct'][pipe]:>7.1f}"
        print(row)
    total = _step_total(summary, num_layers)
    if total is not None:
        verify = summary[PIPE_MARKS[0]]
        line = (
            f"  step total: verify {num_layers} x {verify['duration_us']:.2f}"
            f" = {verify['duration_us'] * num_layers:.1f} us"
        )
        commit = summary.get(PIPE_MARKS[1])
        if commit is not None:
            line += f" + commit {commit['duration_us']:.1f} = {total:.1f} us"
        else:
            line += f" + commit 0 = {total:.1f} us"
        print(f"{line}  ({total / num_layers:.1f} us/layer)")


def _print_delta(immediate: dict, deferred: dict, pipes: tuple, num_layers: int) -> None:
    verify = PIPE_MARKS[0]
    base, fused = immediate.get(verify), deferred.get(verify)
    if base is None or fused is None:
        return
    delta = fused["duration_us"] - base["duration_us"]
    line = f"  verify delta (deferred - immediate): {delta:+.2f} us/inst"
    if abs(delta) > 1e-9:
        for pipe in pipes:
            pipe_delta = fused["pipe_us"][pipe] - base["pipe_us"][pipe]
            line += (
                f" | {pipe.upper()} {pipe_delta:+.2f}"
                f" ({pipe_delta / delta * 100:+.0f}%)"
            )
    print(line)
    base_total = _step_total(immediate, num_layers)
    fused_total = _step_total(deferred, num_layers)
    if base_total is not None and fused_total is not None:
        gap = fused_total - base_total
        print(
            f"  step total delta (deferred - immediate): {gap:+.1f} us/step"
            f" ({gap / base_total * 100:+.1f}%)"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filter", type=str, help="substring filter for case labels")
    parser.add_argument(
        "--rates",
        type=str,
        default="0.2,1.0",
        help="comma-separated acceptance rates to profile",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default="immediate,deferred",
        help="comma-separated paths to profile; the verify-delta row needs both",
    )
    parser.add_argument(
        "--executions",
        type=int,
        default=1,
        help="profiled executions per path; each is L verify calls plus one commit",
    )
    parser.add_argument(
        "--settle",
        type=float,
        default=1.0,
        help="seconds of warmup per case to settle the frequency governor",
    )
    parser.add_argument(
        "--batch",
        type=int,
        help="custom case: batch size; any of these four overrides the preset shapes",
    )
    parser.add_argument(
        "--layers",
        type=int,
        help="custom case: number of layers (unset fields default to 12/11/64/6)",
    )
    parser.add_argument(
        "--heads",
        type=int,
        help="custom case: heads per layer (K=V stays 128; H not in {32, 64} gets"
        " contiguous pages - no recorded serving stride)",
    )
    parser.add_argument(
        "--mtp",
        type=int,
        help="custom case: spec query len (target + draft steps)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.npu.is_available():
        raise SystemExit("requires an Ascend NPU")
    if not _pipe_profiler_options():
        print("warning: AiCMetrics unavailable here; the op summary may lack ratios")
    rates = [float(rate) for rate in args.rates.replace(" ", ",").split(",") if rate]
    labels = [label.strip() for label in args.labels.split(",") if label.strip()]
    print(f"operators: {recoverssm_module.__file__}")
    print(
        f"{args.executions} executions per path, {args.settle:.1f}s settle"
        f" (traces in {TRACE_ROOT}/)"
    )
    if any(
        value is not None for value in (args.batch, args.layers, args.heads, args.mtp)
    ):
        shapes = [
            (
                args.batch or 12,
                args.layers or 11,
                args.heads or 64,
                128,
                128,
                args.mtp or 6,
            )
        ]
        if shapes[0][2] not in SERVING_PAGE_STRIDE:
            print(
                f"note: no recorded serving page stride for H={shapes[0][2]};"
                " pages are allocated contiguous"
            )
    else:
        shapes = SHAPES
    for shape in shapes:
        for rate in rates:
            pattern = RATE_PATTERN.format(rate=rate)
            label = f"{shape_label(shape)} {pattern}"
            if args.filter and args.filter not in label:
                continue
            print(f"== {label} ==", flush=True)
            results = {}
            for path_label in labels:
                results[path_label] = profile_case(args, shape, pattern, path_label)
            found = set().union(*(set(result[1]) for result in results.values()))
            pipes = tuple(pipe for pipe in PIPES if pipe in found)
            print(f"pipe columns: {', '.join(pipe.upper() for pipe in pipes) or 'none'}")
            for path_label in labels:
                _print_block(path_label, results[path_label][0], pipes, shape[1])
            if "immediate" in results and "deferred" in results:
                _print_delta(
                    results["immediate"][0], results["deferred"][0], pipes, shape[1]
                )


if __name__ == "__main__":
    main()
