# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal compile-and-run probe for the TileLang KDA commit kernel.

Builds the smallest supported layout (one layer, one head, window 4),
compiles the kernel with a stack dump every 60s, then runs a single fold
against a known input and checks the result. Every stage prints when it
starts, so a hang names itself instead of freezing a progress bar.

    ASCEND_RT_VISIBLE_DEVICES=0 python tests/ut/ops/probe_kda_tilelang_commit.py
"""

import argparse
import faulthandler
import os
import sys
import time

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_SCRIPT_DIR, "tilelang")):
    sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry or os.getcwd()) != _SCRIPT_DIR]

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.tilelang.kimi.kda_recoverssm import CommitKey, KDACommitJitKernel, _layout_key
from vllm_ascend.ops.tilelang.kimi.kda_recoverssm import HEAD_DIM


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, default=1)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--block-cap", type=int, default=None, help="default: min(64, vector cores)")
    return parser.parse_args()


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
    checkpoint = (
        torch.randn((pages - 1) * row_stride + heads * HEAD_DIM, HEAD_DIM, dtype=torch.float32, device=device)
        * 0.05
    )
    correction = torch.randn(capacity, heads, window, HEAD_DIM, dtype=torch.float32, device=device) * 0.05
    key_gate = torch.randn(capacity, heads, window, 2 * HEAD_DIM, dtype=torch.bfloat16, device=device) * 0.1
    normalized_key = key_gate[..., :HEAD_DIM].contiguous() * 0.1
    decay = torch.rand(capacity, heads, window, HEAD_DIM, dtype=torch.bfloat16, device=device)

    # page i+1 -> page i+1, record row i, args.count accepted tokens
    page_ids = torch.arange(1, batch + 1, dtype=torch.int32, device=device)
    plan = torch.zeros(3, capacity, dtype=torch.int32, device=device)
    plan[0, :batch] = args.count
    plan[1, :batch] = page_ids
    plan[2, :batch] = torch.arange(batch, dtype=torch.int32, device=device)
    # Snapshot the pre-kernel state: src == dst here (the common serving case,
    # final_state_indices == state_indices), so the post-kernel checkpoint
    # already holds the folded state and cannot seed the reference.
    original = checkpoint.clone()

    key = _layout_key(
        capacity,
        window,
        1,
        args.block_cap or min(64, torch.npu.get_device_properties(device).vector_core_num),
        heads=heads,
    )
    kernel = KDACommitJitKernel()
    log(f"compiling commit kernel for {batch}x{heads} heads, count={args.count}...")
    started = time.perf_counter()
    kernel(key, checkpoint, row_stride, correction, normalized_key, decay, page_ids, plan, batch, pages)
    torch.npu.synchronize()
    log(f"compile+run done in {time.perf_counter() - started:.1f}s")

    expected = original.clone()
    for row in range(batch):
        for head in range(heads):
            base = (row + 1) * row_stride + head * HEAD_DIM
            state = expected[base : base + HEAD_DIM].clone()
            for pos in range(args.count):
                # S[v, k] <- S[v, k] * decay[k] + correction[v] * key[k], the same
                # convention as the Triton commit (final_decay is [BK]) and the
                # validated verify fold.
                state = state * decay[row, head, pos].float()[None, :] + (
                    correction[row, head, pos].float()[:, None]
                    * normalized_key[row, head, pos].float()[None, :]
                )
            expected[base : base + HEAD_DIM] = state
    error = (checkpoint - expected).abs().max().item()
    log(f"max abs error: {error:.6f}")
    log("PASS" if error < 1e-2 else "FAIL")
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
