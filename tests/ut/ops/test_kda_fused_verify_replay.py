# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Operator-level tests for the fused KDA RecoverSSM verify replay on Ascend.

This script does NOT need a real GLM5-Next checkpoint. It fabricates the
minimum tensors required by ``KDARecoverSSMCommitContext`` and covers:

    1. fused replay: the verify kernel's in-place fold of the previous
       step's accepted tokens equals the stock commit followed by the
       stock verify
    2. a zero-length replay plan (nothing deferred) keeps the verify's
       output, checkpoint and records bit-identical to the stock call
    3. ``record_indices`` routes each request's records to its slot

Run on an Ascend NPU machine:

    python -m pytest tests/ut/ops/test_kda_fused_verify_replay.py -v
or just:
    python tests/ut/ops/test_kda_fused_verify_replay.py
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.ops.triton.kda.recoverssm import (  # noqa: E402
    KDARecoverSSMCommitContext,
    kda_recoverssm_verify,
)

# The physical card is chosen with ASCEND_RT_VISIBLE_DEVICES; the first
# visible device is ordinal 0 (e.g. ASCEND_RT_VISIBLE_DEVICES=7 -> npu:0).
DEVICE = torch.device("npu:0")
torch.npu.set_device(DEVICE)  # kernel launch uses current device, not DEVICE
DTYPE = torch.bfloat16
HEADS = 2          # A2 UB overflow mitigation: smaller heads*value_dim
KEY_DIM = 8
VALUE_DIM = 8
SPEC_QUERY_LEN = 3  # num_spec + 1
NUM_BLOCKS = 16
NULL_BLOCK_ID = 0   # Ascend uses 0 (not -1 like NVIDIA)

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402
init_device_properties_triton()


def _records(
    capacity: int,
    heads: int,
    spec_q: int,
    key_dim: int,
    value_dim: int,
    device: torch.device,
    g: torch.Generator,
    decay: bool,
) -> SimpleNamespace:
    """Build the ``layer.recoverssm_records`` pool (correction/key-gate plus
    the A5 bfloat16 decay/normalized-key vector records)."""
    correction = torch.randn(
        capacity, heads, spec_q, value_dim, device=device, generator=g, dtype=torch.float32
    )
    kg_cache = torch.randn(
        capacity, heads, spec_q, 2 * key_dim, device=device, generator=g, dtype=DTYPE
    )
    decay_records = normalized_key = None
    if decay:
        # Decay records are exp(gate) in production: strictly positive, so the
        # fixture draws them from [0.1, 1.0). The other records stay randn.
        decay_records = (
            torch.rand(capacity, heads, spec_q, key_dim, device=device, generator=g)
            * 0.9
            + 0.1
        ).to(torch.bfloat16)
        normalized_key = torch.randn(
            capacity, heads, spec_q, key_dim, device=device, generator=g, dtype=torch.bfloat16
        )
    return SimpleNamespace(
        correction=correction,
        key_gate=kg_cache,
        decay_cache=decay_records,
        normalized_key_cache=normalized_key,
    )


def _make_layer(
    heads: int = HEADS,
    key_dim: int = KEY_DIM,
    value_dim: int = VALUE_DIM,
    spec_q: int = SPEC_QUERY_LEN,
    blocks: int = NUM_BLOCKS,
    records: int | None = None,
    seed: int = 0,
    decay: bool = False,
) -> SimpleNamespace:
    """Build a minimal layer compatible with KDARecoverSSMCommitContext.create.

    The context requires ``layer.kv_cache`` to be a 2-tuple of
        (conv_state, state_checkpoint)
    and ``layer.recoverssm_records`` to hold correction/key-gate plus (with
    ``decay``) the bfloat16 decay and normalized-key vector records, the way
    the A5 pages expose them.

    ``records`` sizes the correction/key-gate pool independently of the
    checkpoint's block count (upstream vLLM keeps records in a separate
    ``max_num_reqs`` pool); when omitted the records share the state pool.
    """
    g = torch.Generator(device=DEVICE).manual_seed(seed)

    def randn(*shape, dtype=DTYPE):
        return torch.randn(*shape, device=DEVICE, generator=g, dtype=dtype)

    # Native layout: create() transposes SD -> DS, so build the platform's
    # layout here or conv_dim/state_len get swapped (and BLOCK_D*BLOCK_HISTORY
    # explodes for realistic shapes).
    conv_len = spec_q + 2
    if is_conv_state_dim_first():
        conv_state = randn(blocks, heads * value_dim, conv_len)
    else:
        conv_state = randn(blocks, conv_len, heads * value_dim)
    checkpoint = randn(blocks, heads, value_dim, key_dim, dtype=torch.float32) * 0.1
    record_rows_capacity = blocks if records is None else records

    return SimpleNamespace(
        kv_cache=(conv_state, checkpoint),
        recoverssm_records=_records(
            record_rows_capacity, heads, spec_q, key_dim, value_dim, DEVICE, g, decay
        ),
        A_log=randn(heads) * 0.5,
        dt_bias=randn(heads * value_dim) * 0.5,
        local_num_heads=heads,
        head_dim=value_dim,
        gate_lower_bound=-5.0,
    )


def _make_context(
    num_layers: int = 2,
    heads: int = HEADS,
    key_dim: int = KEY_DIM,
    value_dim: int = VALUE_DIM,
    spec_q: int = SPEC_QUERY_LEN,
    blocks: int = NUM_BLOCKS,
    max_reqs: int = 8,
    records: int | None = None,
    seed: int = 0,
    decay: bool = False,
) -> tuple[KDARecoverSSMCommitContext, list[SimpleNamespace]]:
    """Build a fresh context + layers. Each call gets independent tensors."""
    layers = [
        _make_layer(
            heads, key_dim, value_dim, spec_q, blocks,
            records=records, seed=seed + i, decay=decay,
        )
        for i in range(num_layers)
    ]
    ctx = KDARecoverSSMCommitContext.create(
        layers,
        spec_query_len=spec_q,
        max_num_reqs=max_reqs,
        backend="triton",
    )
    return ctx, layers


def _verify_inputs(heads: int, key_dim: int, value_dim: int, spec_q: int, batch: int, seed: int):
    """Fabricate one speculative window of activations for the batch."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    total_tokens = batch * spec_q

    def randn(*shape, dtype=DTYPE):
        return torch.randn(*shape, device=DEVICE, generator=g, dtype=dtype)

    return (
        randn(1, total_tokens, heads, key_dim),
        randn(1, total_tokens, heads, key_dim),
        randn(1, total_tokens, heads, value_dim),
        randn(1, total_tokens, heads, key_dim),
        randn(1, total_tokens, heads),
    )


# ---------------------------------------------------------------------------
# Test 1: the fused replay in the verify kernel equals commit + stock verify
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("decay", [False, True])
def test_fused_replay_matches_commit_then_verify(decay: bool):
    """``verify(replay_commit_lens=...)`` must equal ``commit(...)`` followed
    by the stock verify: both fold the same accepted records into the
    checkpoint, one inside the verify kernel, one in the commit kernel.

    ``decay`` toggles the bfloat16 decay/normalized-key vector records the
    fold and the commit consume.
    """
    heads, key_dim, value_dim, spec_q = HEADS, KEY_DIM, VALUE_DIM, SPEC_QUERY_LEN
    blocks, batch = NUM_BLOCKS, 2
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
    # Identity slots: the stock commit indexes records by batch row, so both
    # paths must read the same record rows for the comparison to be exact.
    record_rows = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    # The previous step's acceptance counts (what a caller would defer).
    accepted = torch.tensor([2, 1], dtype=torch.int32, device=DEVICE)
    query_start_loc = torch.tensor([0, spec_q, 2 * spec_q], dtype=torch.int32, device=DEVICE)
    q, k, v, raw_g, raw_beta = _verify_inputs(heads, key_dim, value_dim, spec_q, batch, seed=7)

    def run(fused: bool):
        ctx, layers = _make_context(
            num_layers=1, heads=heads, key_dim=key_dim, value_dim=value_dim,
            spec_q=spec_q, blocks=blocks, seed=200, decay=decay,
        )
        layer = layers[0]
        if fused:
            replay_lens = accepted.clamp(0, spec_q)
        else:
            # The stock commit folds the same records into the checkpoint
            # the fused replay folds inside the verify kernel.
            ctx.commit(
                num_accepted_tokens=accepted,
                state_indices=state_indices,
                query_start_loc=query_start_loc,
            )
            replay_lens = None
        records = layer.recoverssm_records
        out = kda_recoverssm_verify(
            q, k, v, raw_g, raw_beta,
            layer.A_log.reshape(-1),
            layer.dt_bias,
            layer.gate_lower_bound,
            layer.kv_cache[1],
            records.correction,
            records.key_gate,
            query_start_loc,
            state_indices,
            spec_q,
            record_indices=record_rows,
            replay_commit_lens=replay_lens,
            decay_cache=records.decay_cache,
            normalized_key_cache=records.normalized_key_cache,
        )
        torch.npu.synchronize()
        return (
            out.clone(),
            layer.kv_cache[1].clone(),
            records.correction.clone(),
            records.key_gate.clone(),
        )

    out_ref, ckpt_ref, corr_ref, kg_ref = run(False)
    out_fused, ckpt_fused, corr_fused, kg_fused = run(True)

    torch.testing.assert_close(
        out_fused.double().cpu(), out_ref.double().cpu(), rtol=1e-3, atol=1e-3
    )
    torch.testing.assert_close(
        ckpt_fused.double().cpu(), ckpt_ref.double().cpu(), rtol=1e-3, atol=1e-3
    )
    torch.testing.assert_close(
        corr_fused.double().cpu(), corr_ref.double().cpu(), rtol=1e-3, atol=1e-3
    )
    torch.testing.assert_close(
        kg_fused.double().cpu(), kg_ref.double().cpu(), rtol=1e-3, atol=1e-3
    )

    print("[PASS] fused replay: matches commit + stock verify")


# ---------------------------------------------------------------------------
# Test 2: a zero-length replay plan keeps the stock verify's behavior
# ---------------------------------------------------------------------------

def test_zero_replay_matches_stock_verify():
    """Nothing deferred (``replay_commit_lens`` all zero) must leave the
    verify's output, checkpoint and records bit-identical to the stock call
    that passes neither optional argument."""
    heads, key_dim, value_dim, spec_q = HEADS, KEY_DIM, VALUE_DIM, SPEC_QUERY_LEN
    blocks, batch = NUM_BLOCKS, 2
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
    record_rows = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    query_start_loc = torch.tensor([0, spec_q, 2 * spec_q], dtype=torch.int32, device=DEVICE)
    q, k, v, raw_g, raw_beta = _verify_inputs(heads, key_dim, value_dim, spec_q, batch, seed=11)

    ctx, layers = _make_context(num_layers=1, seed=300, decay=True)
    layer = layers[0]
    records = layer.recoverssm_records

    def run(replay: bool):
        out = kda_recoverssm_verify(
            q, k, v, raw_g, raw_beta,
            layer.A_log.reshape(-1),
            layer.dt_bias,
            layer.gate_lower_bound,
            layer.kv_cache[1],
            records.correction,
            records.key_gate,
            query_start_loc,
            state_indices,
            spec_q,
            record_indices=record_rows if replay else None,
            replay_commit_lens=(
                torch.zeros(batch, dtype=torch.int32, device=DEVICE) if replay else None
            ),
            decay_cache=records.decay_cache,
            normalized_key_cache=records.normalized_key_cache,
        )
        torch.npu.synchronize()
        return (
            out.clone(),
            layer.kv_cache[1].clone(),
            records.correction.clone(),
            records.key_gate.clone(),
        )

    out_stock, ckpt_stock, corr_stock, kg_stock = run(False)
    out_zero, ckpt_zero, corr_zero, kg_zero = run(True)

    assert torch.equal(out_zero, out_stock), "zero replay changed the verify output"
    assert torch.equal(ckpt_zero, ckpt_stock), "zero replay changed the checkpoint"
    assert torch.equal(corr_zero, corr_stock), "zero replay changed the correction records"
    assert torch.equal(kg_zero, kg_stock), "zero replay changed the key/gate records"

    print("[PASS] zero replay: verify stays bit-identical to the stock call")


# ---------------------------------------------------------------------------
# Test 3: record_indices routes each request's records to its slot
# ---------------------------------------------------------------------------

def test_record_indices_route_records():
    """Two runs over the same batch: one with identity slots, one with the
    slots swapped. The output must match (the state pages are unchanged) and
    each request's records must land in its routed slot."""
    heads, key_dim, value_dim, spec_q = HEADS, KEY_DIM, VALUE_DIM, SPEC_QUERY_LEN
    blocks, batch = NUM_BLOCKS, 2
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
    identity = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    swapped = torch.tensor([1, 0], dtype=torch.int32, device=DEVICE)
    query_start_loc = torch.tensor([0, spec_q, 2 * spec_q], dtype=torch.int32, device=DEVICE)
    q, k, v, raw_g, raw_beta = _verify_inputs(heads, key_dim, value_dim, spec_q, batch, seed=13)

    def run(record_rows: torch.Tensor):
        ctx, layers = _make_context(num_layers=1, seed=400, decay=True)
        layer = layers[0]
        records = layer.recoverssm_records
        out = kda_recoverssm_verify(
            q, k, v, raw_g, raw_beta,
            layer.A_log.reshape(-1),
            layer.dt_bias,
            layer.gate_lower_bound,
            layer.kv_cache[1],
            records.correction,
            records.key_gate,
            query_start_loc,
            state_indices,
            spec_q,
            record_indices=record_rows,
            decay_cache=records.decay_cache,
            normalized_key_cache=records.normalized_key_cache,
        )
        torch.npu.synchronize()
        return out.clone(), records.correction.clone(), records.key_gate.clone()

    out_id, corr_id, kg_id = run(identity)
    out_sw, corr_sw, kg_sw = run(swapped)

    assert torch.equal(out_sw, out_id), "record routing must not change the output"
    # Batch 0's records went to slot 1 and batch 1's to slot 0.
    assert torch.equal(corr_sw[1], corr_id[0]), "batch 0 records did not route to slot 1"
    assert torch.equal(corr_sw[0], corr_id[1]), "batch 1 records did not route to slot 0"
    assert torch.equal(kg_sw[1], kg_id[0]), "batch 0 key/gate did not route to slot 1"
    assert torch.equal(kg_sw[0], kg_id[1]), "batch 1 key/gate did not route to slot 0"

    print("[PASS] record_indices: records route to their slots")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("Fused KDA RecoverSSM verify replay: operator-level verification")
    print(f"Device: {DEVICE}, dtype: {DTYPE}")
    print("=" * 70)

    tests = [
        test_fused_replay_matches_commit_then_verify,
        test_zero_replay_matches_stock_verify,
        test_record_indices_route_records,
    ]

    def expand(test):
        # Honor @pytest.mark.parametrize so running this file as a script
        # exercises the same variants pytest would.
        for mark in getattr(test, "pytestmark", []):
            if mark.name == "parametrize":
                for value in mark.args[1]:
                    yield (test, (value,))
                return
        yield (test, ())

    cases = [case for test in tests for case in expand(test)]
    failed = 0
    for t, args in cases:
        label = t.__name__ if not args else f"{t.__name__}[{args[0]!r}]"
        try:
            print(f"\n--- {label} ---")
            t(*args)
        except Exception as e:
            failed += 1
            print(f"[FAIL] {label}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 70)
    print(f"Results: {len(cases) - failed}/{len(cases)} passed")
    print("=" * 70)
    if failed:
        raise SystemExit(1)
