# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal compile-and-run probe for the TileLang KDA commit kernel.

Builds the smallest supported layout (one layer, one head, window 4),
compiles the kernel with a stack dump every 60s, then runs a single fold
against a known input and checks the result. Every stage prints when it
starts, so a hang names itself instead of freezing a progress bar.

    ASCEND_RT_VISIBLE_DEVICES=0 python tests/ut/ops/probe_kda_tilelang_commit.py
"""

import faulthandler
import os
import sys
import time

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_SCRIPT_DIR, "tilelang")):
    sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry or os.getcwd()) != _SCRIPT_DIR]

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.tilelang.kimi.kda_commit import CommitKey, KDACommitJitKernel


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main():
    faulthandler.dump_traceback_later(60, repeat=True)
    torch.npu.set_device(0)
    torch.manual_seed(61566)
    heads, window, pages, batch = 1, 4, 4, 1
    device = torch.device("npu", 0)
    dim = 128
    capacity = batch + 2
    checkpoint = torch.randn(pages, heads, dim, dim, dtype=torch.float32, device=device) * 0.05
    correction = torch.randn(capacity, heads, window, dim, dtype=torch.float32, device=device) * 0.05
    key_gate = torch.randn(capacity, heads, window, 2 * dim, dtype=torch.bfloat16, device=device) * 0.1
    normalized_key = key_gate[..., :dim].contiguous() * 0.1
    decay = torch.rand(capacity, heads, window, dim, dtype=torch.bfloat16, device=device)

    state_table = torch.tensor(
        [
            value
            for tensor, stride in (
                (checkpoint, checkpoint.stride(0)),
                (correction, correction.stride(0)),
                (normalized_key, normalized_key.stride(0)),
                (decay, decay.stride(0)),
            )
            for value in (tensor.data_ptr(), stride)
        ],
        dtype=torch.int64,
        device=device,
    )
    log(f"state_table {state_table.tolist()}")
    # page 1 -> page 2, record row 0, two accepted tokens
    page_ids = torch.tensor([1], dtype=torch.int32, device=device)
    plan = torch.zeros(3, capacity, dtype=torch.int32, device=device)
    plan[0, 0] = 2
    plan[1, 0] = 2
    plan[2, 0] = 0

    key = CommitKey(
        layers=1,
        heads=heads,
        window=window,
        capacity=capacity,
        index_stride=1,
        state_inner=(dim * dim, dim, 1),
        correction_inner=(window * dim, dim, 1),
        value_tile=dim,
        block_cap=1,
    )
    kernel = KDACommitJitKernel()
    log("compiling commit kernel...")
    started = time.perf_counter()
    kernel(key, state_table, page_ids, plan, batch, pages)
    torch.npu.synchronize()
    log(f"compile+run done in {time.perf_counter() - started:.1f}s")

    expected = checkpoint[1, 0].clone()
    for pos in range(2):
        expected = expected * decay[0, 0, pos].float()[:, None] + (
            correction[0, 0, pos].float()[:, None] * normalized_key[0, 0, pos].float()[None, :]
        ).transpose(0, 1)
    actual = checkpoint[2, 0]
    error = (actual - expected).abs().max().item()
    log(f"max abs error: {error:.6f}")
    log("PASS" if error < 1e-2 else "FAIL")
    faulthandler.cancel_traceback_later()


if __name__ == "__main__":
    main()
