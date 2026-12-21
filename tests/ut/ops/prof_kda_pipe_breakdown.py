# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-kernel MTE2/MTE3/Vector/Cube pipe breakdown of the RecoverSSM kernels.

Companion to ``bench_kda_tilelang_deferred_vs_immediate.py``: the same case
construction and steady state (plan wrapper kernels no-op'd after warmup),
profiled with ``aic_metrics=PipeUtilization`` so the ``op_summary.csv`` that
torch_npu exports carries per-op pipe utilization. Pipe time is ratio x
duration, because CANN reports utilization rather than per-pipe time, and the
pipes overlap, so the shares can sum past 100 percent.

Each path runs its own profile session, so rows are attributed by session;
every profiled execution is the L-layer verify plus one commit. With both
paths profiled, the delta row attributes the fused verify's extra time to
pipes. The fused verify is a Cube + Vector task, so its two sides report
separate MTE2 (AIC: the state prefetch GM->L1; AIV: records, the fold's state
read and the projection workspace GM->UB) and Scalar units; MTE3 is the store
pipe (state write-back, record stores), Vector the arithmetic, Cube the
matrix unit.

    ASCEND_RT_VISIBLE_DEVICES=4 python tests/ut/ops/prof_kda_pipe_breakdown.py \
        --shape 1/1/1/8 --rates 0.2,1.0
"""

import argparse
import csv
import faulthandler
import gc
import os
import time

import torch
import torch_npu  # noqa: F401

# The bench drops tests/ut/ops from sys.path (its tilelang/ directory shadows
# the TileLang distribution), so it has to be imported before vllm_ascend.
from bench_kda_tilelang_deferred_vs_immediate import (
    COMMIT_MARKS,
    PLAN_KERNELS,
    SHAPES,
    TRACE_ROOT,
    VERIFY_MARKS,
    build_case,
    parse_sweep,
    shape_label,
    skipped_kernels,
)
from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler
from vllm.v1.worker.workspace import init_workspace_manager

import vllm_ascend.ops.triton.kda.recoverssm as recoverssm_module
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG

# Table rows and the kernel-name fragments that feed them; the Triton
# (commit_kda_state) and TileLang (kda_commit) commits share the commit row.
PIPE_ROLES = (("verify", VERIFY_MARKS), ("commit", COMMIT_MARKS))
PIPE_MARKS = VERIFY_MARKS + COMMIT_MARKS
# Pipes in column order; each gets a time column and a share column.
PIPES = ("aiv_mte2", "aic_mte2", "mte3", "vector", "cube", "aiv_scalar", "aic_scalar")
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

    Level0 silently drops aic metrics, so the pipe run needs Level1.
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

    Prefix matching also catches the numbered spellings some CANN versions
    write (op_summary_1_1.csv).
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
    """(role, duration us, {pipe: busy fraction}) rows, found pipes, live.

    Header spellings differ across CANN versions, so the name column is found
    by the kernel names it carries and pipe columns by substring. A metric can
    arrive as a ratio column beside a time column; the candidate with live
    values wins, ratios preferred, because a time column can measure core
    occupancy rather than pipe busy time (the vector one tracks the op
    duration even for a near-idle kernel). A ratio above 1.5 is a percentage.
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
    # aiv_time is the whole vector core's occupancy; aiv_vec is the compute
    # pipe this table wants, so the bare "aiv" alias stays out of the search.
    aliases = {
        "aiv_mte2": ("aiv_mte2",),
        "aic_mte2": ("aic_mte2",),
        "mte3": ("aiv_mte3",),
        "vector": ("aiv_vec",),
        "cube": ("cube",),
        "aiv_scalar": ("aiv_scalar",),
        "aic_scalar": ("aic_scalar",),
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
        role = next(
            (
                role
                for role, marks in PIPE_ROLES
                if any(mark in record[name_col] for mark in marks)
            ),
            None,
        )
        if role is None:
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
            # A time column already holds the pipe's busy microseconds; carry
            # the busy fraction so the aggregation scales it per row.
            if is_time[pipe]:
                pipes[pipe] = value / duration if duration > 0 else 0.0
            else:
                pipes[pipe] = value * scales.get(pipe, 1.0)
        rows.append((role, duration, pipes))
    found = tuple(
        pipe
        for pipe in PIPES
        if pipe in pipe_cols and any(ratios.get(pipe, 0.0) != 0.0 for _, _, ratios in rows)
    )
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
    """Print a header and a sample kernel row when every ratio parses as 0."""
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
    """Per-role mean duration and pipe times over one file per directory.

    op_summary and kernel_details list the same kernels, so aggregating both
    would count every kernel twice; the file whose ratios carry live values
    wins the directory.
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
        for role, duration, ratios in rows:
            entries.setdefault(role, []).append((duration, ratios))
    summary = {}
    for role, samples in entries.items():
        count = len(samples)
        total = sum(duration for duration, _ in samples)
        pipe_us = {pipe: 0.0 for pipe in PIPES}
        for duration, ratios in samples:
            for pipe in PIPES:
                pipe_us[pipe] += duration * ratios.get(pipe, 0.0)
        summary[role] = {
            "count": count,
            "duration_us": total / count,
            "pipe_us": {pipe: value / count for pipe, value in pipe_us.items()},
            "pipe_pct": {pipe: value / total * 100 for pipe, value in pipe_us.items()},
        }
    return summary, tuple(pipe for pipe in PIPES if pipe in found)


@torch.inference_mode()
def profile_case(args: argparse.Namespace, shape: tuple, pattern: str, label: str):
    """One profile session for one path; rows belong to it alone."""
    case = build_case(shape, pattern, label, warm_replay_only=True)
    deadline = time.perf_counter() + args.settle
    while time.perf_counter() < deadline:
        case.step()
    torch.npu.synchronize()
    if not all(torch.isfinite(output).all().item() for output in case.outputs):
        raise RuntimeError(f"non-finite verify output for {shape} {pattern} ({label})")
    case.enter_steady_state()
    known = _metric_csvs(TRACE_ROOT)
    with (
        profile(
            activities=[ProfilerActivity.NPU],
            on_trace_ready=tensorboard_trace_handler(TRACE_ROOT),
            **_pipe_profiler_options(),
        ),
        skipped_kernels(recoverssm_module, PLAN_KERNELS),
    ):
        for _ in range(args.executions):
            case.queue_execution()
        torch.npu.synchronize()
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
    # Context creation registers it; drop the reference so its caches free.
    recoverssm_module._commit_contexts.clear()
    del case
    gc.collect()
    torch.npu.empty_cache()
    return summary, pipes


def _step_total(summary: dict, num_layers: int) -> float | None:
    """Per-step wall total: L verify kernels plus the one commit, if any."""
    verify = summary.get("verify")
    if verify is None:
        return None
    total = verify["duration_us"] * num_layers
    commit = summary.get("commit")
    if commit is not None:
        total += commit["duration_us"]
    return total


def _print_block(label: str, summary: dict, pipes: tuple, num_layers: int) -> None:
    print(f"-- {label} --")
    header = f"  {'kernel':<8} {'n':>4} {'us/inst':>11}"
    for pipe in pipes:
        name = pipe.upper()
        header += f" {name + ' us':>9} {name + ' %':>7}"
    print(header)
    for role, _ in PIPE_ROLES:
        stats = summary.get(role)
        if stats is None:
            continue
        row = f"  {role:<8} {stats['count']:>4} {stats['duration_us']:>11.2f}"
        for pipe in pipes:
            row += f" {stats['pipe_us'][pipe]:>9.2f} {stats['pipe_pct'][pipe]:>7.1f}"
        print(row)
    total = _step_total(summary, num_layers)
    if total is not None:
        verify = summary["verify"]
        line = (
            f"  step total: verify {num_layers} x {verify['duration_us']:.2f}"
            f" = {verify['duration_us'] * num_layers:.1f} us"
        )
        commit = summary.get("commit")
        if commit is not None:
            line += f" + commit {commit['duration_us']:.1f} = {total:.1f} us"
        else:
            line += f" + commit 0 = {total:.1f} us"
        print(f"{line}  ({total / num_layers:.1f} us/layer)")


def _print_delta(immediate: dict, deferred: dict, pipes: tuple, num_layers: int) -> None:
    base, fused = immediate.get("verify"), deferred.get("verify")
    if base is None or fused is None:
        return
    delta = fused["duration_us"] - base["duration_us"]
    line = f"  verify delta (tilelang - immediate): {delta:+.2f} us/inst"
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
            f"  step total delta (tilelang - immediate): {gap:+.1f} us/step"
            f" ({gap / base_total * 100:+.1f}%)"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filter", type=str, help="substring filter for case labels")
    parser.add_argument(
        "--shape",
        help="batch/layers/heads/window case, e.g. 1/1/1/8; default is the bench's SHAPES",
    )
    parser.add_argument(
        "--rates",
        type=str,
        default="0.2,1.0",
        help="comma-separated acceptance rates to profile",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default="immediate,tilelang",
        help="comma-separated paths to profile; the verify-delta row needs both",
    )
    parser.add_argument(
        "--executions",
        type=int,
        default=8,
        help="profiled executions per path; each is L verify calls plus one commit",
    )
    parser.add_argument(
        "--settle",
        type=float,
        default=1.0,
        help="seconds of warmup per case to settle the frequency governor",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (HAS_TILELANG and is_950()):
        raise SystemExit("requires TileLang on Ascend 950")
    if not torch.npu.is_available():
        raise SystemExit("requires an Ascend NPU")
    torch.npu.set_device(0)
    init_workspace_manager(torch.device("npu", 0))
    if not _pipe_profiler_options():
        print("warning: AiCMetrics unavailable here; the op summary may lack ratios")
    rates = [float(rate) for rate in args.rates.replace(" ", ",").split(",") if rate]
    labels = [label.strip() for label in args.labels.split(",") if label.strip()]
    shapes = parse_sweep(args.shape) if args.shape else SHAPES
    print(f"operators: {recoverssm_module.__file__}")
    print(
        f"{args.executions} executions per path, {args.settle:.1f}s settle"
        f" (traces in {TRACE_ROOT}/)"
    )
    faulthandler.dump_traceback_later(180, repeat=True)
    try:
        for shape in shapes:
            for rate in rates:
                pattern = f"accept {rate:g}"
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
                if "immediate" in results and "tilelang" in results:
                    _print_delta(
                        results["immediate"][0], results["tilelang"][0], pipes, shape[1]
                    )
    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
