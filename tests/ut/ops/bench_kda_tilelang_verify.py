# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-time A/B of the TileLang and Triton KDA RecoverSSM Verify.

Mirrors ``bench_kda_fused_replay_vs_immediate.py``: sustained steps settle the
card before timing, both paths run an order-balanced mirror of the same case,
and durations come from ``torch.npu.Event`` on the device stream. Host launch
overhead stays out of the number, like the profiler's ``kernel_details.csv``.

The TileLang path covers both the stock Verify and the fused-replay variant
(the replay case stages a pending record through the commit context). The
Triton side always takes ``kda_recoverssm_verify`` directly.

Run under ``ASCEND_RT_VISIBLE_DEVICES`` to pick the card:

    ASCEND_RT_VISIBLE_DEVICES=0 python tests/ut/ops/bench_kda_tilelang_verify.py \
        --heads 96 --window 4 --pairs 20 --settle 5
"""

import argparse
import os
import statistics
import sys
import time
from importlib.util import find_spec
from itertools import accumulate
from types import SimpleNamespace

# Running this file as a script puts tests/ut/ops first on sys.path, where the
# tilelang/ test-package directory shadows the installed TileLang distribution.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_SCRIPT_DIR, "tilelang")):
    sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry or os.getcwd()) != _SCRIPT_DIR]

import torch  # noqa: E402
import torch_npu  # noqa: E402, F401
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager  # noqa: E402

from vllm_ascend.device.device_config import is_950  # noqa: E402
from vllm_ascend.ops.tilelang import HAS_TILELANG  # noqa: E402
from vllm_ascend.ops.tilelang.kimi import kda_recoverssm as tilelang_verify  # noqa: E402
from vllm_ascend.ops.triton.kda import recoverssm as triton_recoverssm  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, default=96, help="KDA head count")
    parser.add_argument("--window", type=int, default=4, choices=range(2, 10), help="speculative window")
    parser.add_argument("--batch", type=int, default=3, help="requests in the timed case")
    parser.add_argument("--pairs", type=int, default=20, help="order-balanced execution pairs")
    parser.add_argument("--settle", type=float, default=5.0, help="seconds of sustained steps before timing")
    return parser.parse_args()


def make_case(heads, window, batch):
    device, dim = torch.device("npu", 0), 128
    capacity = batch + 2
    starts = list(accumulate([window] * batch, initial=0))
    blocks = list(range(1, batch + 1))
    indices = torch.tensor(blocks, dtype=torch.int32, device=device)[:, None].repeat(1, window)[:, 0]
    q, k, v = torch.randn(1, starts[-1], 3 * heads, dim, dtype=torch.bfloat16, device=device).split(heads, dim=2)
    gate = torch.randn_like(q).contiguous()
    row_stride = heads * dim * dim + dim
    storage = torch.randn(batch + 3, row_stride, device=device) * 0.05
    state = storage.as_strided((batch + 3, heads, dim, dim), (row_stride, dim * dim, dim, 1))
    shape = (capacity, heads, window, dim)
    call = dict(
        q=q,
        k=k,
        v=v,
        raw_g=gate,
        raw_beta=torch.randn(1, starts[-1], heads, dtype=q.dtype, device=device),
        A_log=torch.randn(heads, device=device) * 0.1,
        dt_bias=torch.randn(heads * dim, device=device) * 0.1,
        lower_bound=-5.0,
        checkpoint_state=state,
        correction_cache=torch.zeros(shape, device=device),
        kg_cache=torch.zeros((*shape[:-1], 2 * dim), dtype=q.dtype, device=device),
        query_start_loc=torch.tensor(starts, dtype=torch.int32, device=device),
        state_indices=indices,
        spec_query_len=window,
        out=torch.zeros(v.shape, dtype=q.dtype, device=device),
        decay_cache=torch.zeros(shape, dtype=q.dtype, device=device),
        normalized_key_cache=torch.zeros(shape, dtype=q.dtype, device=device),
    )
    layer = SimpleNamespace(
        recoverssm_records=SimpleNamespace(correction=call["correction_cache"], key_gate=call["kg_cache"]),
        gate_lower_bound=-5.0,
        kv_cache=(None, state),
    )
    tilelang_verify.prepare_kda_verify([layer])
    owner = getattr(call["correction_cache"], tilelang_verify.VERIFY_OWNER_ATTRIBUTE, None)
    if owner is None:
        raise RuntimeError(
            "TileLang KDA Verify preparation was skipped: "
            f"HAS_TILELANG={HAS_TILELANG}, is_950={is_950()}, "
            f"tilelang.ascend={find_spec('tilelang.ascend') is not None}. "
            "The bench needs TileLang on Ascend 950."
        )
    return SimpleNamespace(call=call, layer=layer, owner=owner)


def time_both(tile_call, triton_call, pairs, settle):
    def run_tile():
        tilelang_verify.kda_recoverssm_verify(**tile_call)

    def run_triton():
        triton_recoverssm.kda_recoverssm_verify(**triton_call)

    def settle_card():
        for _ in range(20):
            run_tile()
            run_triton()
        torch.npu.synchronize()
        deadline = time.perf_counter() + settle
        while time.perf_counter() < deadline:
            for _ in range(16):
                run_tile()
                run_triton()
            torch.npu.synchronize()

    for _ in range(20):
        run_tile()
        run_triton()
    torch.npu.synchronize()
    settle_card()
    tile = []
    triton = []
    for index in range(pairs):
        # Mirror the order so launch order cannot bias either median.
        order = (run_tile, tile), (run_triton, triton)
        if index % 2:
            order = order[::-1]
        for fn, sink in order:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.npu.synchronize()
            sink.append(start.elapsed_time(end))
    return tile, triton


def main():
    args = parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(61566)
    init_workspace_manager(torch.device("npu", 0))
    try:
        case = make_case(args.heads, args.window, args.batch)
        tile, triton = time_both(case.call, case.call, args.pairs, args.settle)
    finally:
        torch.npu.synchronize()
        reset_workspace_manager()
    tile_med = statistics.median(tile)
    triton_med = statistics.median(triton)
    print(f"heads={args.heads} window={args.window} batch={args.batch}")
    print(f"  TileLang verify : {tile_med:.4f} ms  (n={len(tile)})")
    print(f"  Triton  verify  : {triton_med:.4f} ms  (n={len(triton)})")
    print(f"  speedup         : {triton_med / tile_med:.2f}x")


if __name__ == "__main__":
    main()
