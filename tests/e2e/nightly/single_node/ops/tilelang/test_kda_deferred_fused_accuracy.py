# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Randomized accuracy check of the fused TileLang KDA deferred verify.

200 cases sweep batch, layer and head counts, per-step acceptance counts and
the numerical range of every input while staying inside the operator's
supported layout: square 128x128 heads, window 4 (window 8 does not fit the
fused kernel's UB budget), bf16 activations, fp32 checkpoint and record
caches, decay in [0, 1) and the bounded-gate serving ranges the framework
feeds the kernel.

Every case runs the stock Triton immediate path on identical inputs and
checks the deferred contract: step k's output sees the state the immediate
path committed after step k-1, and the checkpoint the deferred path writes
during step k matches the immediate checkpoint after step k-1.

The batch and head pools stay small on purpose. The TileLang kernel is
specialized on both, so every new pair costs a JIT compile.
"""

import gc
import importlib.util
import random
from pathlib import Path

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

import vllm_ascend.ops.triton.kda.recoverssm as recoverssm_module
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG

pytestmark = [
    pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950"),
    pytest.mark.skip_global_cleanup,
]

HEAD_DIM = 128
WINDOW = 4
STEPS = 3
BATCHES = (1, 16, 30)
HEAD_COUNTS = (1, 16, 96)
LAYER_COUNTS = (1, 2)
CASES = 200
# Both paths run the same fp32 fold, so outputs only differ by bf16 rounding
# and the order of the fp32 updates.
TOLERANCES = {
    "out": (2**-7, 2**-14, 1.0),
    "correction": (2**-10, 2**-16, 0.01),
    "state": (2**-10, 2**-16, 0.01),
}


def _load_bench():
    path = Path(__file__).resolve().parents[5] / "ut" / "ops" / "bench_kda_tilelang_deferred_vs_immediate.py"
    spec = importlib.util.spec_from_file_location("kda_deferred_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _case(index: int):
    """Deterministic parameters for one case, drawn from the supported pools."""
    rng = random.Random(20261219 + index)
    batch = rng.choice(BATCHES)
    layers = rng.choice(LAYER_COUNTS)
    heads = rng.choice(HEAD_COUNTS)
    scale = rng.uniform(0.5, 2.0)
    seed = rng.randrange(1 << 20)
    counts = tuple(tuple(rng.randint(0, WINDOW) for _ in range(batch)) for _ in range(STEPS))
    return batch, layers, heads, scale, seed, counts


def _tensor(case, layer: int, name: str):
    if name == "out":
        return case.outputs[layer]
    if name == "state":
        return case.layers[layer].kv_cache[1]
    return case.layers[layer].recoverssm_records.correction


def _assert_close(actual, expected, name: str, context: str) -> None:
    rtol, atol, limit = TOLERANCES[name]
    actual = actual.detach().float().cpu()
    expected = expected.detach().float().cpu()
    if not bool(torch.isfinite(actual).all()):
        bad = torch.nonzero(~torch.isfinite(actual))
        raise AssertionError(
            f"{context}: {name} has {bad.shape[0]} non-finite values,"
            f" first at {bad[:4].tolist()}"
        )
    error = (actual.double() - expected.double()).abs()
    ratio = float((error <= atol + rtol * expected.double().abs()).double().mean())
    worst = float(error.max())
    assert ratio >= 0.99, f"{context}: {name} mixed-tolerance pass ratio {ratio:.5f} < 0.99"
    assert worst <= limit, f"{context}: {name} maximum absolute error {worst:.3e} > {limit}"


@pytest.fixture(scope="module", autouse=True)
def worker_workspace():
    pytest.importorskip("tilelang.ascend")
    torch.npu.set_device(0)
    reset_workspace_manager()
    init_workspace_manager(torch.device("npu", 0))
    yield
    torch.npu.synchronize()
    reset_workspace_manager()


@pytest.mark.parametrize("index", range(CASES))
@torch.inference_mode()
def test_random_fused_deferred_accuracy(index, worker_workspace):
    """The fused deferred path must match the immediate path on every case."""
    bench = _load_bench()
    batch, layers, heads, scale, seed, counts = _case(index)
    shape = (batch, layers, heads, HEAD_DIM, HEAD_DIM, WINDOW)
    label = f"case {index} B={batch} L={layers} H={heads} scale={scale:.2f} seed={seed}"
    immediate = bench.build_case(shape, "full", "immediate", layers, True, "triton", seed, scale)
    fused = bench.build_case(shape, "full", "tilelang", layers, True, "auto", seed, scale)
    committed = []
    try:
        with bench._defer_all_batches():
            for step in range(STEPS):
                values = torch.tensor(counts[step], dtype=torch.int32, device="npu")
                immediate.counts.copy_(values)
                fused.counts.copy_(values)
                immediate.step(stage_sync=True)
                fused.step(stage_sync=True)
                torch.npu.synchronize()
                for layer in range(layers):
                    context = f"{label} step {step} layer {layer}"
                    for name in ("out", "correction"):
                        _assert_close(_tensor(fused, layer, name), _tensor(immediate, layer, name), name, context)
                committed.append(
                    [_tensor(immediate, layer, "state").detach().float().cpu().clone() for layer in range(layers)]
                )
                if step:
                    # Step k's verify folds step k-1's deferred records, so the
                    # deferred checkpoint matches the immediate one a step late.
                    for layer in range(layers):
                        context = f"{label} state step {step} layer {layer}"
                        _assert_close(_tensor(fused, layer, "state"), committed[step - 1][layer], "state", context)
    finally:
        recoverssm_module._deferred_replay_contexts.clear()
        del immediate, fused
        gc.collect()
        if index % 20 == 19:
            torch.npu.empty_cache()
