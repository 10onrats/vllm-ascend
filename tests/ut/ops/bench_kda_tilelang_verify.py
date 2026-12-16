# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Latency comparison of the TileLang and Triton GLM KDA Verify paths.

Run on one Ascend 950 NPU:

    ASCEND_RT_VISIBLE_DEVICES=0 python3 tests/ut/ops/bench_kda_tilelang_verify.py
"""

import argparse
import sys
import time
from importlib.util import find_spec
from pathlib import Path

# tests/ut/ops/tilelang is the TileLang unit-test package. Running this file
# from tests/ut/ops puts that directory first on sys.path, where the test
# package shadows the real tilelang installation.
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:] = [entry for entry in sys.path if entry and Path(entry).resolve() != _SCRIPT_DIR]

import torch  # noqa: E402
import torch_npu  # noqa: E402, F401
from vllm.v1.worker.workspace import init_workspace_manager  # noqa: E402

from vllm_ascend.ops.tilelang.kda_chunked_verify import GLMParallelVerify  # noqa: E402
from vllm_ascend.ops.triton.kda import recoverssm  # noqa: E402
from vllm_ascend.ops.triton.kda.chunked_verify import KDAChunkedVerifyWorkspace  # noqa: E402

DIM = 128
LOWER_BOUND = -5.0
DEFAULT_WARMUP = 30
DEFAULT_ITERS = 200


def _make_inputs(batch: int, heads: int, window: int, device):
    total_tokens = batch * window
    q, k, v, gate = [
        torch.randn((1, total_tokens, heads, DIM), device=device, dtype=torch.bfloat16) for _ in range(4)
    ]
    beta = torch.randn((1, total_tokens, heads), device=device, dtype=torch.bfloat16)
    a_log = torch.randn(heads, device=device) * 0.25
    bias = torch.randn(heads * DIM, device=device) * 0.1
    pages = torch.arange(batch, 0, -1, dtype=torch.int32, device=device)
    starts = torch.arange(batch + 1, dtype=torch.int32, device=device) * window
    checkpoint = torch.randn((batch + 1, heads, DIM, DIM), device=device, dtype=torch.bfloat16)
    return q, k, v, gate, beta, a_log, bias, checkpoint, starts, pages


def _records(capacity: int, heads: int, window: int, device):
    correction = torch.zeros((capacity, heads, window, DIM), dtype=torch.float32, device=device)
    key_gate = torch.zeros((capacity, heads, window, 2 * DIM), dtype=torch.bfloat16, device=device)
    decay = torch.zeros_like(correction, dtype=torch.bfloat16)
    normalized_key = torch.zeros_like(decay)
    return correction, key_gate, decay, normalized_key


def _bench(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / iters * 1e6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="2/64/6,8/64/6,16/64/6,32/64/6,64/64/6")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    args = parser.parse_args()
    if find_spec("tilelang.ascend") is None:
        raise SystemExit("tilelang.ascend is not importable; check the TileLang Ascend installation")
    # GLMParallelVerify compares tensor.device against the owner device, and
    # torch.device("npu") without an index never equals a tensor's "npu:0".
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    init_workspace_manager(device)

    print(" batch/heads/window   tilelang us   triton us   speedup   triton path")
    for case in args.cases.split(","):
        batch, heads, window = (int(x) for x in case.split("/"))
        q, k, v, gate, beta, a_log, bias, checkpoint, starts, pages = _make_inputs(batch, heads, window, device)
        capacity = batch + 2
        owner = GLMParallelVerify(capacity=capacity, heads=heads, window=window, device=device)
        owner.bind(checkpoint, {})
        workspace = KDAChunkedVerifyWorkspace.for_worker(capacity, heads, device, window=window)
        staged = workspace is not None and workspace.supports(q, k, v, checkpoint, batch, window, LOWER_BOUND)

        tilelang_calls = 0

        def run_tilelang():
            nonlocal tilelang_calls
            correction, key_gate, decay, normalized_key = _records(capacity, heads, window, device)
            out = torch.empty_like(v)
            if (
                owner(
                    q,
                    k,
                    v,
                    gate,
                    beta,
                    a_log,
                    bias,
                    LOWER_BOUND,
                    checkpoint,
                    correction,
                    key_gate,
                    starts,
                    pages,
                    out,
                    decay,
                    normalized_key,
                )
                is not None
            ):
                tilelang_calls += 1

        def run_triton():
            correction, key_gate, decay, normalized_key = _records(capacity, heads, window, device)
            out = torch.empty_like(v)
            recoverssm.kda_recoverssm_verify(
                q,
                k,
                v,
                gate,
                beta,
                a_log,
                bias,
                LOWER_BOUND,
                checkpoint,
                correction,
                key_gate,
                starts,
                pages,
                window,
                out=out,
                decay_cache=decay,
                normalized_key_cache=normalized_key,
                chunked_workspace=workspace,
            )

        tilelang_us = _bench(run_tilelang, args.warmup, args.iters)
        triton_us = _bench(run_triton, args.warmup, args.iters)
        if tilelang_calls != args.warmup + args.iters:
            raise SystemExit(
                f"case {case}: TileLang path rejected the inputs "
                f"(owner device {owner.device}, q device {q.device}, layout {owner.layout(checkpoint)}); "
                "check GLMParallelVerify._eligible"
            )
        speedup = (triton_us - tilelang_us) / triton_us * 100
        path = "staged" if staged else "recurrent"
        print(
            f" {batch:>5}/{heads:>3}/{window:>3}      {tilelang_us:>9.2f}   {triton_us:>9.2f}   "
            f"{speedup:>+7.2f}%   {path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
