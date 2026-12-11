# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full-flow A/B of the deferred KDA replay over a synthetic acceptance trace.

``bench_kda_fused_replay_vs_immediate.py`` answers "which kernel is faster" by
reading device durations out of a profiler trace. This script answers the
question behind it: what a decode step costs end to end, host staging
included. It drives the real stage/verify/commit pipeline over a trace whose
per-step acceptance rate is drawn around a mean, so the deferred side's
pending replay is exercised the way serving does it - some steps defer, some
fold on the spot, and the two paths see the very same tokens.

Wall-clock per step is the number to compare: the kernel-time bench cannot
see the host launch cost of staging (about 25 us per step), and that cost is
part of what the deferred path pays for every step it stages.

Run under ``ASCEND_RT_VISIBLE_DEVICES`` to pick the card (device npu:0):

    ASCEND_RT_VISIBLE_DEVICES=7 python tests/ut/ops/bench_kda_full_flow.py \
        --steps 400 --std 0.15 --rates 0.0,0.2,0.4,0.6,0.8,1.0
"""

import argparse
import gc
import os
import sys
import time

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_kda_fused_replay_vs_immediate as bench  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400, help="timed decode steps per rate")
    parser.add_argument(
        "--std",
        type=float,
        default=0.15,
        help="per-step standard deviation of the acceptance rate",
    )
    parser.add_argument(
        "--rates", type=str, default="0.0,0.2,0.4,0.6,0.8,1.0", help="mean rates to sweep"
    )
    parser.add_argument("--warmup", type=int, default=50, help="untimed steps per rate")
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--shape", type=str, help="B,L,H,K,V,Q; default is the bench's first")
    return parser.parse_args()


def parse_shape(spec: str | None) -> tuple:
    if spec is None:
        return bench.SHAPES[0]
    shape = tuple(int(value) for value in spec.split(","))
    if len(shape) != 6:
        raise ValueError("the shape needs B,L,H,K,V,Q")
    return shape


def build_trace(rate: float, std: float, steps: int, batch: int, spec_q: int, seed: int):
    """Per-step accepted counts, spread across the batch like the bench does."""
    generator = torch.Generator().manual_seed(seed)
    drawn = (torch.randn(steps, generator=generator) * std + rate).clamp(0.0, 1.0)
    rows = [
        bench.acceptance_counts(f"rate {value:.4f}", batch, spec_q)
        for value in drawn.tolist()
    ]
    return torch.tensor(rows, dtype=torch.int32, device="npu")


def run_steps(case, trace, steps: int) -> float:
    """Wall-clock microseconds per step, launches and host work included."""
    torch.npu.synchronize()
    start = time.perf_counter()
    for step in range(steps):
        case.counts.copy_(trace[step])
        case.step()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / steps * 1e6


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if not torch.npu.is_available():
        raise SystemExit("requires an Ascend NPU")
    shape = parse_shape(args.shape)
    batch, _, _, _, _, spec_q = shape
    rates = [float(value) for value in args.rates.split(",")]
    cases = {
        label: bench.build_case(shape, "rate 0.5", label)
        for label in ("immediate", "deferred")
    }
    print(f"shape: {bench.shape_label(shape)} (B / L / H / Q), {args.steps} steps per rate")
    print(
        "| Mean rate | Measured rate | immediate us/step | deferred us/step"
        " | deferred vs immediate |"
    )
    print("|---:|---:|---:|---:|---:|")
    for rate in rates:
        trace = build_trace(rate, args.std, args.steps + args.warmup, batch, spec_q, args.seed)
        for case in cases.values():
            run_steps(case, trace[: args.warmup], args.warmup)
        immediate = run_steps(cases["immediate"], trace[args.warmup :], args.steps)
        deferred = run_steps(cases["deferred"], trace[args.warmup :], args.steps)
        measured = trace[args.warmup :].sum().item() / (args.steps * batch * spec_q)
        delta = (immediate - deferred) / immediate * 100
        print(
            f"| {rate:.1f} | {measured:.3f} | {immediate:.2f} | {deferred:.2f}"
            f" | {delta:+.2f}% |",
            flush=True,
        )
    del cases
    gc.collect()
    torch.npu.empty_cache()


if __name__ == "__main__":
    main()
