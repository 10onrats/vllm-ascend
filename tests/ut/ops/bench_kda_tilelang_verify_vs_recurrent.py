# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the TileLang GLM KDA Verify with the recurrent verifier that Atlas A5
runs by default, on identical inputs and in the same timing loop.

``KDA_CHUNKED_VERIFY`` is an A3 capability, so the Triton chunked path from
#24619 never runs on A5 in production. Pass ``--with-staged`` to time it on the
same card as a same-algorithm reference; it is forced through a workspace and
is not the A5 baseline.

Accuracy is judged only between the TileLang kernel and an independent FP64
token recurrence under the mixed-tolerance rule of the Kimi Verify e2e test.
The Triton paths are timing baselines only. The production path is run once
against the reference to confirm that the recurrence matches the GLM formula.

Run on one Ascend 950 NPU:

    ASCEND_RT_VISIBLE_DEVICES=0 python3 tests/ut/ops/bench_kda_tilelang_verify_vs_recurrent.py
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
DEFAULT_CASES = "2/64/6,8/64/6,16/64/6,32/64/6,64/64/6"
DEFAULT_WARMUP = 30
DEFAULT_ITERS = 200
INPUT_SEED = 20261217
# Mixed-tolerance rule of tests/e2e/.../tilelang/test_kda_recoverssm.py per dtype:
# (rtol, atol, maximum absolute error); at least 99% of the elements must fall
# within atol + rtol * |golden|.
GOLDEN_TOLERANCE = {
    torch.bfloat16: (2**-6, 2**-6, 1.0),
    torch.float32: (2**-10, 2**-16, 0.01),
}
GOLDEN_PASS_RATIO = 0.99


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


def _make_outputs(v: torch.Tensor, capacity: int, heads: int, window: int, device):
    """Records and output of one path, allocated once and reused like serving."""
    correction = torch.zeros((capacity, heads, window, DIM), dtype=torch.float32, device=device)
    key_gate = torch.zeros((capacity, heads, window, 2 * DIM), dtype=torch.bfloat16, device=device)
    decay = torch.zeros((capacity, heads, window, DIM), dtype=torch.bfloat16, device=device)
    normalized_key = torch.zeros_like(decay)
    return correction, key_gate, decay, normalized_key, torch.empty_like(v)


def _run_tilelang(owner, inputs, outputs):
    q, k, v, gate, beta, a_log, bias, checkpoint, starts, pages = inputs
    correction, key_gate, decay, normalized_key, out = outputs
    return owner(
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


def _run_triton(inputs, outputs, window: int, workspace):
    q, k, v, gate, beta, a_log, bias, checkpoint, starts, pages = inputs
    correction, key_gate, decay, normalized_key, out = outputs
    return recoverssm.kda_recoverssm_verify(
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


def _bench(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) / iters * 1e6


def _golden(inputs):
    """Independent FP64 token recurrence for the output and numerical records."""
    q, k, v, gate, beta, a_log, bias, checkpoint, starts, pages = inputs
    q, k, v, gate, beta, a_log, bias, checkpoint = (
        tensor.detach().to(device="cpu", dtype=torch.float64)
        for tensor in (q, k, v, gate, beta, a_log, bias, checkpoint)
    )
    heads, dim = checkpoint.shape[1:3]
    starts, pages = starts.tolist(), pages.tolist()
    out = torch.zeros_like(v)
    records = {}
    for row, block in enumerate(pages):
        current = checkpoint[block].clone()
        corrections, decays, normalized_keys = [], [], []
        for token in range(starts[row], starts[row + 1]):
            key, query = k[0, token], q[0, token]
            key_norm = torch.linalg.vector_norm(key, dim=-1, keepdim=True)
            query_norm = torch.linalg.vector_norm(query, dim=-1, keepdim=True)
            key = key / torch.where(key_norm == 0, 1.0, key_norm)
            query = query / torch.where(query_norm == 0, 1.0, query_norm) * dim**-0.5
            gate_input = gate[0, token] + bias.view(heads, dim)
            a = a_log.view(heads, 1).exp()
            decay = (LOWER_BOUND * torch.sigmoid(a * gate_input)).exp()
            current = current * decay[:, None, :]
            correction = beta[0, token].sigmoid()[:, None] * (v[0, token] - (current * key[:, None, :]).sum(-1))
            corrections.append(correction)
            decays.append(decay)
            normalized_keys.append(key)
            current = current + correction[:, :, None] * key[:, None, :]
            out[0, token] = (current * query[:, None, :]).sum(-1)
        records[row] = tuple(torch.stack(values, dim=1) for values in (corrections, decays, normalized_keys))
    return out, records


def _format(label: str, actual: torch.Tensor, golden: torch.Tensor):
    rtol, atol, limit = GOLDEN_TOLERANCE[actual.dtype]
    error = (actual.to(device="cpu", dtype=torch.float64) - golden).abs()
    ratio = float((error <= atol + rtol * golden.abs()).double().mean())
    maximum = float(error.max())
    passed = ratio >= GOLDEN_PASS_RATIO and maximum <= limit
    return f"{label} {'PASS' if passed else 'FAIL'}(r={ratio:.3f},max={maximum:.1e})", passed


def _check_outputs(outputs, inputs, golden_out, golden_records):
    """Judge one path against the FP64 reference; return (report, passed)."""
    correction, key_gate, decay, normalized_key, out = outputs
    k, starts, pages = inputs[1], inputs[8].tolist(), inputs[9].tolist()
    batch, length = len(pages), starts[1] - starts[0]
    stacked = [torch.stack([golden_records[row][index] for row in range(batch)]) for index in range(3)]
    fields, passed = [], True
    for label, actual, golden in (
        ("out", out, golden_out),
        ("corr", correction[:batch, :, :length], stacked[0]),
        ("decay", decay[:batch, :, :length], stacked[1]),
        ("nkey", normalized_key[:batch, :, :length], stacked[2]),
    ):
        text, ok = _format(label, actual, golden)
        fields.append(text)
        passed &= ok
    raw_key_exact = True
    for row in range(batch):
        span = slice(starts[row], starts[row + 1])
        raw_key_exact &= torch.equal(key_gate[row, :, :length, :DIM].cpu(), k[0, span].transpose(0, 1).cpu())
    fields.append("kg " + ("bit-exact" if raw_key_exact else "DIFF"))
    return "  ".join(fields), passed and raw_key_exact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default=DEFAULT_CASES)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    parser.add_argument(
        "--with-staged",
        action="store_true",
        help="also time the A3-only Triton chunked path on this card as a reference",
    )
    args = parser.parse_args()
    if find_spec("tilelang.ascend") is None:
        raise SystemExit("tilelang.ascend is not importable; check the TileLang Ascend installation")
    # GLMParallelVerify compares tensor.device against the owner device, and
    # torch.device("npu") without an index never equals a tensor's "npu:0".
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    init_workspace_manager(device)

    header = " batch/heads/window   tilelang us   recurrent us   speedup"
    if args.with_staged:
        header += "   staged us (ref)"
    print(header)
    print(
        "golden: FP64 token recurrence; bf16 rtol=atol=2^-6 max<=1.0, "
        "fp32 rtol=2^-10 atol=2^-16 max<=0.01, pass ratio>=0.99"
    )
    tally = {}
    for case in args.cases.split(","):
        batch, heads, window = (int(x) for x in case.split("/"))
        torch.manual_seed(INPUT_SEED + batch)
        inputs = _make_inputs(batch, heads, window, device)
        q, k, v, checkpoint = inputs[0], inputs[1], inputs[2], inputs[7]
        checkpoint_before = checkpoint.clone()
        capacity = batch + 2
        owner = GLMParallelVerify(capacity=capacity, heads=heads, window=window, device=device)
        owner.bind(checkpoint, {})

        workspace = None
        if args.with_staged:
            candidate = KDAChunkedVerifyWorkspace.for_worker(capacity, heads, device, window=window)
            if candidate is not None and candidate.supports(q, k, v, checkpoint, batch, window, LOWER_BOUND):
                workspace = candidate

        # Accuracy first: the first TileLang call also pays the JIT compile,
        # which must stay outside the timed loop.
        golden_out, golden_records = _golden(inputs)
        tilelang_outputs = _make_outputs(v, capacity, heads, window, device)
        recurrent_outputs = _make_outputs(v, capacity, heads, window, device)
        staged_outputs = _make_outputs(v, capacity, heads, window, device) if workspace is not None else None
        if _run_tilelang(owner, inputs, tilelang_outputs) is None:
            raise SystemExit(f"case {case}: TileLang path rejected the inputs; check GLMParallelVerify._eligible")
        _run_triton(inputs, recurrent_outputs, window, None)
        torch.npu.synchronize()
        if not torch.equal(checkpoint, checkpoint_before):
            raise SystemExit(f"case {case}: a Verify path modified the checkpoint")
        print(f"   golden (FP64) checks, case {case}:", flush=True)
        report, passed = _check_outputs(tilelang_outputs, inputs, golden_out, golden_records)
        print(f"     tilelang: {report}", flush=True)
        passed_count, total = tally.get("tilelang", (0, 0))
        tally["tilelang"] = (passed_count + passed, total + 1)
        # The production path is not an accuracy target; it only proves that
        # the FP64 recurrence implements the same formula as the GLM kernels.
        sanity, formula_ok = _check_outputs(recurrent_outputs, inputs, golden_out, golden_records)
        if not formula_ok:
            raise SystemExit(f"case {case}: the FP64 reference does not match the production path: {sanity}")
        print("     reference formula confirmed by the production path", flush=True)

        accepted = 0

        def run_tilelang():
            nonlocal accepted
            if _run_tilelang(owner, inputs, tilelang_outputs) is not None:
                accepted += 1

        tilelang_us = _bench(run_tilelang, args.warmup, args.iters)
        recurrent_us = _bench(lambda: _run_triton(inputs, recurrent_outputs, window, None), args.warmup, args.iters)
        if accepted != args.warmup + args.iters:
            raise SystemExit(f"case {case}: TileLang path rejected the inputs during timing")
        line = (
            f" {batch:>5}/{heads:>3}/{window:>3}      {tilelang_us:>9.2f}   "
            f"{recurrent_us:>12.2f}   {recurrent_us / tilelang_us:>6.2f}x"
        )
        if args.with_staged:
            if workspace is not None:
                run_staged = lambda: _run_triton(inputs, staged_outputs, window, workspace)
                staged_us = _bench(run_staged, args.warmup, args.iters)
                line += f"   {staged_us:>14.2f}"
            else:
                line += "     not supported"
        print(line, flush=True)
    for label, (passed_count, total) in tally.items():
        print(f"{label}: {passed_count}/{total} cases pass the golden tolerance", flush=True)


if __name__ == "__main__":
    main()
