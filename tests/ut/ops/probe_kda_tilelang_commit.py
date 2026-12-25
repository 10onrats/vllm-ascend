# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal compile-and-run probe for the TileLang KDA commit kernel.

Builds the smallest supported layout, compiles the kernel with a stack dump
every 60s, runs one fold per layer against a known input and checks the
result. ``--time`` afterwards launches the kernel ``--launches`` times under
torch_npu.profiler and prints the mean kernel duration. ``--layers N`` folds
N layers in one launch (the per-layer wave loops run back to back on every
block) instead of one launch per layer. Every stage prints when it starts,
so a hang names itself instead of freezing a progress bar.

    ASCEND_RT_VISIBLE_DEVICES=0 python tests/ut/ops/probe_kda_tilelang_commit.py
"""

import argparse
import csv
import faulthandler
import os
import sys
import time

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_SCRIPT_DIR, "tilelang")):
    sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry or os.getcwd()) != _SCRIPT_DIR]

import torch  # noqa: E402
import torch_npu  # noqa: E402, F401
from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler  # noqa: E402

from vllm_ascend.ops.tilelang.kimi.kda_recoverssm import HEAD_DIM, _layout_key, _make_commit_jit  # noqa: E402


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, default=1)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--block-cap", type=int, default=None, help="default: min(64, vector cores)")
    parser.add_argument("--time", action="store_true", help="report the mean kernel duration")
    parser.add_argument("--launches", type=int, default=64)
    parser.add_argument("--layers", type=int, default=1, help="fold N layers in one launch")
    return parser.parse_args()


def kernel_us() -> float:
    """Mean kda_commit duration over this process's latest trace."""
    own = f"_{os.getpid()}_"
    paths = [
        os.path.join(dirpath, "kernel_details.csv")
        for dirpath, _, names in os.walk("npu_profile_trace")
        if own in dirpath and "kernel_details.csv" in names
    ]
    latest = max(paths, key=os.path.getmtime)
    with open(latest, newline="", encoding="utf-8") as handle:
        records = list(csv.reader(handle))
    header = [column.strip().lower() for column in records[0]]
    duration_col = next(i for i, column in enumerate(header) if "duration" in column)
    durations = [float(r[duration_col]) for r in records[1:] if any("kda_commit" in cell for cell in r)]
    return sum(durations) / len(durations)


def fold_error(checkpoint, original, correction, normalized_key, decay, batch, heads, row_stride, count):
    """Max abs error of the folded checkpoint against the reference recurrence."""
    expected = original.clone()
    for row in range(batch):
        for head in range(heads):
            base = (row + 1) * row_stride + head * HEAD_DIM
            state = expected[base : base + HEAD_DIM].clone()
            for pos in range(count):
                # S[v, k] <- S[v, k] * decay[k] + correction[v] * key[k], the same
                # convention as the Triton commit (final_decay is [BK]) and the
                # validated verify fold.
                state = state * decay[row, head, pos].float()[None, :] + (
                    correction[row, head, pos].float()[:, None] * normalized_key[row, head, pos].float()[None, :]
                )
            expected[base : base + HEAD_DIM] = state
    return (checkpoint - expected).abs().max().item()


def main():
    args = parse_args()
    faulthandler.dump_traceback_later(60, repeat=True)
    torch.npu.set_device(0)
    torch.manual_seed(61566)
    heads, window, pages = args.heads, 4, args.batch + 2
    batch = args.batch
    device = torch.device("npu", 0)
    capacity = batch + 2
    row_stride = heads * HEAD_DIM
    layers = []
    for _ in range(args.layers):
        checkpoint = (
            torch.randn((pages - 1) * row_stride + heads * HEAD_DIM, HEAD_DIM, dtype=torch.float32, device=device)
            * 0.05
        )
        correction = torch.randn(capacity, heads, window, HEAD_DIM, dtype=torch.float32, device=device) * 0.05
        key_gate = torch.randn(capacity, heads, window, 2 * HEAD_DIM, dtype=torch.bfloat16, device=device) * 0.1
        normalized_key = key_gate[..., :HEAD_DIM].contiguous() * 0.1
        decay = torch.rand(capacity, heads, window, HEAD_DIM, dtype=torch.bfloat16, device=device)
        layers.append((checkpoint, correction, normalized_key, decay))

    # page i+1 -> page i+1, record row i, args.count accepted tokens
    page_ids = torch.arange(1, batch + 1, dtype=torch.int32, device=device)
    plan = torch.zeros(3, capacity, dtype=torch.int32, device=device)
    plan[0, :batch] = args.count
    plan[1, :batch] = page_ids
    plan[2, :batch] = torch.arange(batch, dtype=torch.int32, device=device)
    # Snapshot the pre-kernel state: src == dst here (the common serving case,
    # final_state_indices == state_indices), so the post-kernel checkpoint
    # already holds the folded state and cannot seed the reference.
    originals = [layer[0].clone() for layer in layers]

    key = _layout_key(
        capacity,
        window,
        1,
        args.block_cap or min(64, torch.npu.get_device_properties(device).vector_core_num),
        heads=heads,
    )
    kernel = _make_commit_jit(args.layers)
    tensors = [tensor for group in zip(*layers) for tensor in group]
    launch = lambda: kernel(*tensors, page_ids, plan, row_stride, batch, pages, key=key)  # noqa: E731
    log(f"compiling commit kernel for {args.layers} layers x {batch}x{heads} heads, count={args.count}...")
    started = time.perf_counter()
    launch()
    torch.npu.synchronize()
    log(f"compile+run done in {time.perf_counter() - started:.1f}s")

    error = max(
        fold_error(layer[0], original, *layer[1:], batch, heads, row_stride, args.count)
        for layer, original in zip(layers, originals)
    )
    log(f"max abs error: {error:.6f}")
    log("PASS" if error < 1e-2 else "FAIL")
    if args.time:
        launch()
        torch.npu.synchronize()
        with profile(
            activities=[ProfilerActivity.NPU],
            on_trace_ready=tensorboard_trace_handler("npu_profile_trace"),
        ):
            for _ in range(args.launches):
                launch()
            torch.npu.synchronize()
        log(f"kda_commit: {kernel_us():.3f} us per launch over {args.launches} launches")
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
