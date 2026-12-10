# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gantt timeline of the deferred KDA verify step.

Runs only the deferred case - L fused-replay verify kernels per execution,
no commit kernel - under ``torch_npu.profiler``, reads the per-kernel
start/duration rows the trace CSVs carry, and renders:

* an ASCII Gantt of the median execution per acceptance rate: one bar per
  layer's verify kernel, positioned at its start time, so the launch gaps
  between kernels are the whitespace between bars;
* ``kda_deferred_timeline.html``: an SVG timeline with every measured
  execution (one row each, red ticks for launch gaps), openable in any
  browser.

Run under ``ASCEND_RT_VISIBLE_DEVICES`` to pick the card (device npu:0):

    ASCEND_RT_VISIBLE_DEVICES=3 python tests/ut/ops/bench_kda_deferred_timeline.py \
        --filter "12 / 11 / 64" --rates 0.0,0.2,1.0
"""

import argparse
import gc
import os
import statistics
import sys
import time

import torch
import torch_npu  # noqa: F401
from torch_npu.profiler import (
    ProfilerActivity,
    profile,
    tensorboard_trace_handler,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_kda_fused_replay_vs_immediate as bench  # noqa: E402

BAR_CHARS = 60


@torch.inference_mode()
def measure(args: argparse.Namespace, shape: tuple, pattern: str) -> dict:
    """Profile the deferred case; return per-execution kernel rows."""
    case = bench.build_case(shape, pattern, "deferred")
    deadline = time.perf_counter() + args.settle
    while time.perf_counter() < deadline:
        case.step()
    torch.npu.synchronize()
    if not all(torch.isfinite(output).all().item() for output in case.outputs):
        raise RuntimeError(f"non-finite verify output for {shape} {pattern}")
    case.reset_state()

    num_layers = len(case.layers)
    expected = args.execs * num_layers
    # Deferred steady state: seed this step's acceptance into the pending
    # slots so the profiled verifies fold real replay lens.
    case.context.commit_lens[: case.batch].copy_(case.counts)
    case.stage()
    known = bench._trace_csvs(bench.TRACE_ROOT)
    with profile(
        activities=[ProfilerActivity.NPU],
        on_trace_ready=tensorboard_trace_handler(bench.TRACE_ROOT),
        **bench._profiler_options(),
    ), bench.skipped_kernels(bench.recoverssm_module, bench.PLAN_KERNELS):
        for _ in range(args.execs):
            case.launch_verify()
        torch.npu.synchronize()
    rows = [row for row in bench._new_kernel_rows(bench.TRACE_ROOT, known) if bench.VERIFY_MARK in row[0]]
    if len(rows) != expected:
        raise RuntimeError(
            f"expected {expected} verify kernels for {pattern}, the trace holds {len(rows)}"
        )
    rows = _normalize_start_units(rows, num_layers)
    fake_starts = all(row[2] == index for index, row in enumerate(rows))
    if fake_starts:
        # This CANN's CSV carries no start column: the bars are laid out
        # back to back and gaps are unavailable; durations stay real.
        rows = _sequential_starts(rows)
    executions = [rows[i * num_layers : (i + 1) * num_layers] for i in range(args.execs)]
    del case
    gc.collect()
    torch.npu.empty_cache()
    return {"executions": executions, "num_layers": num_layers, "fake_starts": fake_starts}


def _normalize_start_units(rows: list, num_layers: int) -> list:
    """The start column's unit differs across CANN versions; match it to us."""
    first = rows[:num_layers]
    deltas = [b[2] - a[2] for a, b in zip(first, first[1:])]
    med_dur = statistics.median([row[1] for row in first])
    if deltas and med_dur and statistics.median(deltas) / med_dur > 50:
        return [(name, dur, start / 1000.0) for name, dur, start in rows]
    return rows


def _sequential_starts(rows: list) -> list:
    start = 0.0
    out = []
    for name, dur, _ in rows:
        out.append((name, dur, start))
        start += dur
    return out


def _exec_stats(execution: list) -> dict:
    t0 = execution[0][2]
    wall = execution[-1][2] + execution[-1][1] - t0
    verify = sum(row[1] for row in execution)
    gaps = [b[2] - (a[2] + a[1]) for a, b in zip(execution, execution[1:])]
    return {"t0": t0, "wall": wall, "verify": verify, "gaps": gaps}


def _median_execution(executions: list) -> list:
    ranked = sorted(executions, key=lambda execution: sum(row[1] for row in execution))
    return ranked[len(ranked) // 2]


def render_ascii(label: str, data: dict) -> None:
    execution = _median_execution(data["executions"])
    stats = _exec_stats(execution)
    note = " (no start column: bars back to back, gaps unknown)" if data["fake_starts"] else ""
    print(f"\n{label} - median of {len(data['executions'])} executions{note}")
    print(
        f"verify/layer {stats['verify'] / data['num_layers']:.1f} us"
        f"   step wall {stats['wall']:.1f} us"
        f"   launch gaps {sum(stats['gaps']):.1f} us"
        f" ({sum(stats['gaps']) / stats['wall'] * 100:.1f}%)"
    )
    if stats["gaps"]:
        print(
            f"gap/layer: median {statistics.median(stats['gaps']):.1f} us,"
            f" max {max(stats['gaps']):.1f} us"
        )
    us_per_char = stats["wall"] / BAR_CHARS
    for index, (_, dur, start) in enumerate(execution):
        offset = int(round((start - stats["t0"]) / us_per_char))
        width = max(1, int(round(dur / us_per_char)))
        print(f"  L{index:02d}  +{start - stats['t0']:7.1f}  {dur:6.1f}  |{' ' * offset}{'#' * width}")


def write_html(path: str, sections: list) -> None:
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>KDA deferred verify timeline</title>",
        "<style>",
        "body{font-family:ui-monospace,monospace;background:#14161a;color:#c8ccd0;margin:16px}",
        "h1{font-size:15px} h2{font-size:13px;margin:20px 0 4px;font-weight:normal}",
        "p{font-size:12px;color:#888} svg{display:block}",
        "</style></head><body>",
        "<h1>KDA deferred verify - kernel timeline</h1>",
        "<p>one row = one execution (L verify kernels); blue = kernel, red = launch gap,"
        " orange row = median execution; hover a bar for its numbers</p>",
    ]
    for label, data in sections:
        parts.append(_section_svg(label, data))
    parts.append("</body></html>")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("".join(parts))


def _tick_step(wall: float) -> float:
    for step in (50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0):
        if wall / step <= 8:
            return step
    return 5000.0


def _section_svg(label: str, data: dict) -> str:
    executions = data["executions"]
    median = _median_execution(executions)
    stats = _exec_stats(median)
    wall = max(_exec_stats(execution)["wall"] for execution in executions)
    left, width, row_h = 70, 900, 16
    px = width / wall
    height = 8 + row_h * len(executions) + 34
    parts = [
        f"<h2>{label} - verify/layer {stats['verify'] / data['num_layers']:.1f} us,"
        f" wall {stats['wall']:.1f} us, gaps {sum(stats['gaps']):.1f} us</h2>",
        f"<svg width='{width + left + 30}' height='{height}' xmlns='http://www.w3.org/2000/svg'>",
    ]
    y_axis = height - 24
    tick = _tick_step(wall)
    mark = 0.0
    while mark <= wall:
        x = left + mark * px
        parts.append(f"<line x1='{x:.1f}' y1='0' x2='{x:.1f}' y2='{y_axis}' stroke='#333'/>")
        parts.append(f"<text x='{x:.1f}' y='{y_axis + 14}' font-size='10' fill='#888'>{mark:.0f}</text>")
        mark += tick
    parts.append(f"<text x='{left + width + 8}' y='{y_axis + 14}' font-size='10' fill='#888'>us</text>")
    for index, execution in enumerate(executions):
        e_stats = _exec_stats(execution)
        y = 4 + index * row_h
        color = "#e8a33d" if execution is median else "#5b8db8"
        parts.append(f"<text x='0' y='{y + 11}' font-size='10' fill='#888'>exec {index}</text>")
        for layer, (_, dur, start) in enumerate(execution):
            x = left + (start - e_stats["t0"]) * px
            w = max(dur * px, 1.0)
            tip = f"exec {index} layer {layer}: {dur:.1f} us at +{start - e_stats['t0']:.1f} us"
            parts.append(
                f"<rect x='{x:.1f}' y='{y}' width='{w:.1f}' height='11' fill='{color}'>"
                f"<title>{tip}</title></rect>"
            )
        for a, b in zip(execution, execution[1:]):
            gap = b[2] - (a[2] + a[1])
            if gap * px < 0.5:
                continue
            x = left + (a[2] + a[1] - e_stats["t0"]) * px
            parts.append(
                f"<rect x='{x:.1f}' y='{y + 3}' width='{max(gap * px, 1.0):.1f}' height='5'"
                f" fill='#c0504d'><title>launch gap {gap:.1f} us</title></rect>"
            )
    parts.append("</svg>")
    return "".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filter", type=str, help="substring filter for case labels")
    parser.add_argument("--rates", type=str, default="0.0,0.2,1.0", help="comma-separated rates")
    parser.add_argument("--execs", type=int, default=3, help="profiled executions per case")
    parser.add_argument("--settle", type=float, default=1.0, help="warmup seconds per case")
    parser.add_argument("--out", type=str, default="kda_deferred_timeline.html", help="output html path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.npu.is_available():
        raise SystemExit("requires an Ascend NPU")
    rates = [float(rate) for rate in args.rates.split(",")]
    print(f"operators: {bench.recoverssm_module.__file__}")
    print(f"timing: torch_npu.profiler kernel rows (traces in {bench.TRACE_ROOT}/)")
    print(f"{args.execs} profiled executions per case, {args.settle:.1f}s settle per case")
    sections = []
    for shape in bench.SHAPES:
        base = bench.shape_label(shape)
        if args.filter and args.filter not in base:
            continue
        for rate in rates:
            pattern = bench.RATE_PATTERN.format(rate=rate)
            data = measure(args, shape, pattern)
            render_ascii(f"{base} {pattern}", data)
            sections.append((f"{base} {pattern}", data))
    if sections:
        write_html(args.out, sections)
        print(f"\ntimeline html: {args.out}")


if __name__ == "__main__":
    main()
