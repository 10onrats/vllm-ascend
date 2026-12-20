# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Randomized accuracy check of the fused TileLang KDA deferred verify.

200 cases at the default window of 4 sweep batch (1 to 512), layers (1 to 23)
and the per-rank head counts Kimi and GLM serve under TP 1/2/4/8, plus per-step
acceptance counts and the numerical range of every input, while staying
inside the operator's supported layout: square 128x128 heads, window 2 to 9,
bf16 activations, fp32 checkpoint and record caches, decay in [0, 1) and the
bounded-gate serving ranges the framework feeds the kernel. Every other
supported window repeats a 40-case sample of the same sweep, because the
fold, push and apply loops are specialized on the window.

Every case runs the stock Triton immediate path on identical inputs and
checks the deferred contract: step k's output sees the state the immediate
path committed after step k-1, and the checkpoint the deferred path writes
during step k matches the immediate checkpoint after step k-1.

The state pools of a case must fit the card twice over (immediate and
fused), so the layer count is capped by a memory budget per (batch, heads)
pair. The TileLang kernel is specialized on batch and heads, so the cases
share a bounded pool of pairs: every new pair costs a JIT compile.
"""

import gc
import importlib.util
import os
import random
from functools import cache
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
DEFAULT_WINDOW = 4
WINDOWS = (2, 3, 5, 6, 7, 8, 9)
STEPS = 3
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
# Kimi serves 96 heads and GLM 64; the pool is their per-rank counts under
# TP 1/2/4/8, which is what the operator sees on one card.
HEAD_COUNTS = (8, 12, 16, 24, 32, 48, 64, 96)
MAX_LAYERS = 23
CASES = 200
WINDOW_CASES = 40
# Both paths allocate a full state pool, so the budget covers the pair and
# leaves room for the records, the workspace and the allocator's rounding.
CASE_BUDGET = 32 << 30
# Each distinct (batch, heads) pair compiles a kernel; cap how many the 200
# cases spread over so the suite stays inside a nightly time budget.
HEADS_PER_BATCH = 3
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


def _layer_bytes(bench, batch: int, heads: int, window: int) -> int:
    """Mirror build_case's per-layer allocation, including page strides."""
    slots = batch + 2
    page_stride = bench.SERVING_PAGE_STRIDE.get(heads)
    if page_stride is None:
        state = slots * heads * HEAD_DIM * HEAD_DIM * 4
        conv = slots * 3 * heads * HEAD_DIM * (window + 2) * 2
    else:
        state = slots * page_stride * 4
        conv = slots * 2 * page_stride * 2
    records = slots * heads * window * HEAD_DIM * (4 + 2 + 2 + 2)
    # build_case also clones the state and conv into the case's reset snapshot.
    return 2 * (state + conv) + records


def _max_layers(bench, batch: int, heads: int, window: int) -> int:
    per_layer = 2 * _layer_bytes(bench, batch, heads, window)
    return min(MAX_LAYERS, CASE_BUDGET // per_layer)


@cache
def _combos(bench, window: int) -> tuple:
    """Deterministic (batch, heads) pairs that fit the memory budget.

    Every batch size keeps a few head counts so the sweep spans the whole
    batch range instead of the pairs a uniform sample happens to draw.
    """
    rng = random.Random(20261219)
    combos = []
    for batch in BATCHES:
        feasible = [heads for heads in HEAD_COUNTS if _max_layers(bench, batch, heads, window) >= 1]
        if feasible:
            chosen = rng.sample(feasible, min(HEADS_PER_BATCH, len(feasible)))
            combos.extend((batch, heads) for heads in chosen)
    return tuple(combos)


def _case(index: int, bench, combos: tuple, window: int):
    """Deterministic parameters for one case, drawn from the supported pools."""
    rng = random.Random(20261219 + index)
    batch, heads = rng.choice(combos)
    layers = rng.randint(1, _max_layers(bench, batch, heads, window))
    scale = rng.uniform(0.5, 2.0)
    seed = rng.randrange(1 << 20)
    counts = [list(rng.randint(0, window) for _ in range(batch)) for _ in range(STEPS)]
    if not any(counts[0]):
        # Step 1 replays what step 0 deferred, so step 0 must accept something
        # or the case only ever exercises the unfold path.
        counts[0][0] = window
    return batch, layers, heads, scale, seed, tuple(tuple(step) for step in counts)


def _sweep():
    """The serving window gets the full sweep; the others share its shape draw."""
    cases = [pytest.param(DEFAULT_WINDOW, index, id=f"w{DEFAULT_WINDOW}-{index}") for index in range(CASES)]
    cases.extend(
        pytest.param(window, index, id=f"w{window}-{index}") for window in WINDOWS for index in range(WINDOW_CASES)
    )
    return cases


def _tensor(case, layer: int, name: str):
    if name == "out":
        return case.outputs[layer]
    if name == "state":
        return case.layers[layer].kv_cache[1]
    return case.layers[layer].recoverssm_records.correction


def _assert_close(actual, expected, name: str, context: str) -> None:
    rtol, atol, limit = TOLERANCES[name]
    actual = actual.detach().float().cpu().double()
    expected = expected.detach().float().cpu().double()
    if not bool(torch.isfinite(actual).all()):
        bad = torch.nonzero(~torch.isfinite(actual))
        raise AssertionError(f"{context}: {name} has {bad.shape[0]} non-finite values, first at {bad[:4].tolist()}")
    error = (actual - expected).abs()
    ratio = float((error <= atol + rtol * expected.abs()).double().mean())
    worst = float(error.max())
    assert ratio >= 0.99, f"{context}: {name} mixed-tolerance pass ratio {ratio:.5f} < 0.99"
    assert worst <= limit, f"{context}: {name} maximum absolute error {worst:.3e} > {limit}"


@pytest.fixture(scope="module", autouse=True)
def worker_workspace():
    pytest.importorskip("tilelang.ascend")
    torch.npu.set_device(0)
    # vllm pins the CPU thread count to one for its workers, but the reference
    # comparison converts multi-gigabyte state tensors: on a single core that
    # costs minutes per case instead of well under a second.
    threads = torch.get_num_threads()
    torch.set_num_threads(min(32, os.cpu_count() or 1))
    reset_workspace_manager()
    init_workspace_manager(torch.device("npu", 0))
    yield
    torch.npu.synchronize()
    reset_workspace_manager()
    torch.set_num_threads(threads)


@pytest.mark.parametrize("window, index", _sweep())
@torch.inference_mode()
def test_random_fused_deferred_accuracy(window, index, worker_workspace):
    """The fused deferred path must match the immediate path on every case."""
    bench = _load_bench()
    batch, layers, heads, scale, seed, counts = _case(index, bench, _combos(bench, window), window)
    shape = (batch, layers, heads, HEAD_DIM, HEAD_DIM, window)
    label = f"case {index} Q={window} B={batch} L={layers} H={heads} scale={scale:.2f} seed={seed}"
    immediate = bench.build_case(shape, "full", "immediate", layers, True, "triton", seed, scale, warm_replay_only=True)
    fused = bench.build_case(shape, "full", "tilelang", layers, True, "auto", seed, scale, warm_replay_only=True)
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
                if step and any(counts[step - 1]):
                    # The plan this stage consumed carries the previous step's
                    # deferred counts; a plan the gate already used would
                    # silently measure the unfold path alone.
                    staged = fused.context.replay_lens[:batch]
                    assert bool((staged > 0).any().item()), f"{label}: the deferred gate staged no fold"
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
