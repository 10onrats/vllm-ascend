# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Probe whether the Atlas A5 Cube accepts FP32 operands in T.gemm.

The GLM Verify projection currently casts its FP32 probes to BF16 before the
Cube GEMM because TileLang rejects mixed-dtype operands. This probe compiles
the same [M, K] x [K, N] GEMM with BF16 and then FP32 operands, checks the
result against torch, and reports the per-call time. A compile or launch
failure for FP32 means the hardware or backend does not take it.

Run on one Ascend 950 NPU:

    ASCEND_RT_VISIBLE_DEVICES=0 python3 tests/ut/ops/probe_cube_fp32.py
"""

import sys
import time
from pathlib import Path

# tests/ut/ops/tilelang is the TileLang unit-test package. Running this file
# from tests/ut/ops puts that directory first on sys.path, where the test
# package shadows the real tilelang installation.
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:] = [entry for entry in sys.path if entry and Path(entry).resolve() != _SCRIPT_DIR]

import tilelang  # noqa: E402
import tilelang.ascend.language as T  # noqa: E402
import torch  # noqa: E402
import torch_npu  # noqa: E402, F401

M = N = K = 128
WARMUP = 20
ITERS = 200
OPERAND_DTYPES = (("bfloat16", torch.bfloat16), ("float32", torch.float32))


def report_validator():
    from tilelang.language.dtypes import validate_gemm_ab_dtypes

    for a_dtype, b_dtype in (("bfloat16", "bfloat16"), ("float32", "float32"), ("float32", "bfloat16")):
        try:
            validate_gemm_ab_dtypes(a_dtype, b_dtype)
            print(f"validator: {a_dtype} x {b_dtype} allowed", flush=True)
        except Exception as error:  # noqa: BLE001 - the probe reports the verdict verbatim
            print(f"validator: {a_dtype} x {b_dtype} rejected: {error}", flush=True)


def make_kernel(dtype: str):
    @T.prim_func
    def cube_gemm(
        a_ptr: T.Tensor((M, K), dtype),  # type: ignore[valid-type]
        b_ptr: T.Tensor((N, K), dtype),  # type: ignore[valid-type]
        c_ptr: T.Tensor((M, N), "float32"),  # type: ignore[valid-type]
    ):
        with T.Kernel(1) as _bx:
            with T.Cube():
                a_l1 = T.alloc_l1((M, K), dtype)
                b_l1 = T.alloc_l1((N, K), dtype)
                c_l0 = T.alloc_l0c((M, N), "float32")
                # Same flag protocol as the GLM Verify kernel: FIX releases the
                # accumulator before MMAD and reads L0C only after MMAD is done.
                T.ascend_set_flag("FIX_M", 0)
                T.copy(a_ptr[0:M, 0:K], a_l1)
                T.copy(b_ptr[0:N, 0:K], b_l1)
                T.ascend_set_flag("MTE2_MTE1", 0)
                T.ascend_set_flag("MTE2_MTE1", 1)
                T.ascend_wait_flag("MTE2_MTE1", 0)
                T.ascend_wait_flag("MTE2_MTE1", 1)
                T.ascend_wait_flag("FIX_M", 0)
                T.gemm(a_l1, b_l1, c_l0, transpose_B=True, clear_accum=True)
                T.ascend_set_flag("MTE1_MTE2", 0)
                T.ascend_set_flag("MTE1_MTE2", 1)
                T.ascend_set_flag("M_FIX", 0)
                T.ascend_wait_flag("M_FIX", 0)
                T.copy(c_l0, c_ptr[0:M, 0:N])
                T.ascend_set_flag("FIX_M", 0)
                T.ascend_wait_flag("FIX_M", 0)

    return cube_gemm


def probe(name: str, torch_dtype, device):
    torch.manual_seed(0)
    a = torch.randn((M, K), dtype=torch_dtype, device=device)
    b = torch.randn((N, K), dtype=torch_dtype, device=device)
    c = torch.zeros((M, N), dtype=torch.float32, device=device)
    try:
        kernel = tilelang.compile(
            make_kernel(name),
            target="ascend",
            execution_backend="tvm_ffi",
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
        )
    except Exception as error:  # noqa: BLE001 - the probe reports every failure verbatim
        print(f"[{name}] compile FAILED: {type(error).__name__}: {error}", flush=True)
        return
    try:
        kernel(a, b, c)
        torch.npu.synchronize()
    except Exception as error:  # noqa: BLE001
        print(f"[{name}] launch FAILED: {type(error).__name__}: {error}", flush=True)
        return
    expected = a.cpu().double() @ b.cpu().double().T
    max_error = (c.double().cpu() - expected).abs().max().item()
    for _ in range(WARMUP):
        kernel(a, b, c)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(ITERS):
        kernel(a, b, c)
    torch.npu.synchronize()
    us = (time.perf_counter() - start) / ITERS * 1e6
    print(f"[{name}] OK  max_abs_err={max_error:.3e}  {us:.1f} us per call (launch included)", flush=True)


def main():
    report_validator()
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    for name, torch_dtype in OPERAND_DTYPES:
        probe(name, torch_dtype, device)


if __name__ == "__main__":
    main()
