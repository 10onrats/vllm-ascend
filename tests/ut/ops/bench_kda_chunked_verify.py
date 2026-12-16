"""Latency comparison of the KDA Verify paths on an Ascend NPU.

Three implementations share one entry point and one set of inputs:

* ``staged``: the three-kernel chunked path (prepare / project / solve).
* ``fused``: the same work in one kernel per (request, head).
* ``recurrent``: the per-token fallback that runs when the chunked dispatch
  gate rejects the shape.

Run on one NPU:

    ASCEND_RT_VISIBLE_DEVICES=0 python tests/ut/ops/bench_kda_chunked_verify.py
"""

import argparse
import time

import torch

from vllm.v1.worker.workspace import WorkspaceManager
from vllm_ascend.ops.triton.kda import chunked_verify, recoverssm
from vllm_ascend.ops.triton.kda.chunked_verify import KDAChunkedVerifyWorkspace

DIM = 128
LOWER_BOUND = -5.0
WARMUP = 20
ITERS = 200


def _make_inputs(batch: int, heads: int, window: int):
    device = torch.device("npu")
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


def _records(q, batch: int, heads: int, window: int):
    device = q.device
    out = torch.empty_like(q[..., :DIM])
    correction = torch.empty((batch, heads, window, DIM), dtype=torch.float32, device=device)
    key_gate = torch.empty((batch, heads, window, 2 * DIM), dtype=q.dtype, device=device)
    decay_cache, normalized_key_cache = recoverssm.allocate_kda_verify_caches(key_gate)
    return out, correction, key_gate, decay_cache, normalized_key_cache


def _workspace(max_requests: int, heads: int, window: int, device):
    manager = WorkspaceManager(device)
    original = chunked_verify.current_workspace_manager
    chunked_verify.current_workspace_manager = lambda: manager
    try:
        return KDAChunkedVerifyWorkspace.for_worker(max_requests, heads, device, window=window)
    finally:
        chunked_verify.current_workspace_manager = original


def _run(inputs, records, workspace, window: int, mode: str, items: int = 1):
    q, k, v, gate, beta, a_log, bias, checkpoint, starts, pages = inputs
    out, correction, key_gate, decay_cache, normalized_key_cache = records
    if mode == "recurrent":
        workspace = None
    else:
        # recoverssm imported the symbol by name; patch its binding.
        original = recoverssm.launch_kda_chunked_verify

        def patched(*args, **kwargs):
            kwargs["fused"] = mode == "fused"
            kwargs["items_per_program"] = items
            return original(*args, **kwargs)

        recoverssm.launch_kda_chunked_verify = patched
        try:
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
                decay_cache=decay_cache,
                normalized_key_cache=normalized_key_cache,
                chunked_workspace=workspace,
            )
            return
        finally:
            recoverssm.launch_kda_chunked_verify = original
        return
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
        decay_cache=decay_cache,
        normalized_key_cache=normalized_key_cache,
        chunked_workspace=workspace,
    )


def _bench(inputs, records, workspace, window: int, mode: str, iters: int, items: int = 1):
    for _ in range(WARMUP):
        _run(inputs, records, workspace, window, mode, items)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        _run(inputs, records, workspace, window, mode, items)
    torch.npu.synchronize()
    return (time.perf_counter() - start) / iters * 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="2/64/6,4/32/6,8/16/6,16/8/6,64/64/6", help="batch/heads/window triples")
    parser.add_argument("--iters", type=int, default=ITERS)
    parser.add_argument("--items", type=int, default=1, help="items per fused program")
    args = parser.parse_args()
    print(f"{'batch/heads/window':>20} {'items':>5} {'staged us':>10} {'fused us':>10} {'recurrent us':>13} {'fused vs staged':>16}")
    for case in args.cases.split(","):
        batch, heads, window = (int(part) for part in case.split("/"))
        inputs = _make_inputs(batch, heads, window)
        records = _records(inputs[0], batch, heads, window)
        workspace = _workspace(batch, heads, window, torch.device("npu"))
        staged = _bench(inputs, records, workspace, window, "staged", args.iters)
        fused = _bench(inputs, records, workspace, window, "fused", args.iters, args.items)
        recurrent = _bench(inputs, records, workspace, window, "recurrent", args.iters)
        delta = (staged - fused) / staged * 100
        print(
            f"{case:>20} {args.items:>5} {staged:>10.2f} {fused:>10.2f} {recurrent:>13.2f} {delta:>+15.2f}%"
        )


if __name__ == "__main__":
    main()
