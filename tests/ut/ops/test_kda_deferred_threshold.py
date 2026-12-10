# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Operator-level tests for the fused-replay deferral state machine on Ascend.

Drives ``KDARecoverSSMCommitContext.stage_replay``/``commit`` through the
boundary cases the acceptance-rate threshold creates:

    1. a deferred steady state (the commit defers, the next verify folds in
       kernel) matches the stock commit-then-verify pipeline across steps
    2. the deferred→immediate transition is a hybrid step — the verify still
       folds the pending lens, then the commit folds its own — and the
       immediate→deferred transition is free (nothing pending); both match
       the stock pipeline
    3. pure speculative steps carry no request mapping: the batch row is
       then the request slot (the plan kernel's identity)
    4. the pending owner check drops a stale count when a record slot is
       reused by a request on a different checkpoint slot
    5. a record slot absent from one step's spec rows keeps its pending count
       (the request may just not be spec-decoding that step); true departures
       are cleared at admission
    6. a slot whose request prefills again is cleared (the builder's signal
       for a newcomer, resume or recompute), even when the newcomer repeats
       the departed owner's (request slot, state slot) pair
    7. the batch threshold picks the mode: below it the commit folds
       immediately, at or above it the accepted tokens move to the pending
       replay

The multi-step pipelines route records through NON-identity request slots
and feed the deferred side's commit a slot-indexed acceptance buffer (as
serving does), so the commit's record-row mapping is exercised for real.
Every comparison ends on an immediate (hybrid) step so the final checkpoints
agree: a deferred step's accepted tokens sit in the pending lens until the
next step folds them.

Run on an Ascend NPU machine:

    python -m pytest tests/ut/ops/test_kda_deferred_threshold.py -v
or just:
    python tests/ut/ops/test_kda_deferred_threshold.py
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

import vllm_ascend.ops.triton.kda.recoverssm as recoverssm  # noqa: E402
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID  # noqa: E402
from vllm_ascend.ops.triton.kda.recoverssm import (  # noqa: E402
    KDARecoverSSMCommitContext,
    kda_recoverssm_verify,
)

DEVICE = torch.device("npu:0")
torch.npu.set_device(DEVICE)
DTYPE = torch.bfloat16
HEADS = 2
KEY_DIM = 8
VALUE_DIM = 8
SPEC_QUERY_LEN = 3
NUM_BLOCKS = 16
MAX_REQS = 8

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402
init_device_properties_triton()


def _records(capacity, heads, spec_q, key_dim, value_dim, device, g):
    correction = torch.randn(
        capacity, heads, spec_q, value_dim, device=device, generator=g, dtype=torch.float32
    )
    kg_cache = torch.randn(
        capacity, heads, spec_q, 2 * key_dim, device=device, generator=g, dtype=DTYPE
    )
    # The commit path reads only these records: the operator contract makes
    # the decay and normalized-key caches mandatory on every layer.
    decay_records = (
        torch.rand(capacity, heads, spec_q, key_dim, device=device, generator=g) * 0.9 + 0.1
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


def _make_layer(heads=HEADS, key_dim=KEY_DIM, value_dim=VALUE_DIM, spec_q=SPEC_QUERY_LEN,
                blocks=NUM_BLOCKS, records=8, seed=0):
    g = torch.Generator(device=DEVICE).manual_seed(seed)

    def randn(*shape, dtype=DTYPE):
        return torch.randn(*shape, device=DEVICE, generator=g, dtype=dtype)

    conv_len = spec_q + 2
    if is_conv_state_dim_first():
        conv_state = randn(blocks, heads * value_dim, conv_len)
    else:
        conv_state = randn(blocks, conv_len, heads * value_dim)
    checkpoint = randn(blocks, heads, value_dim, key_dim, dtype=torch.float32) * 0.1
    return SimpleNamespace(
        kv_cache=(conv_state, checkpoint),
        recoverssm_records=_records(records, heads, spec_q, key_dim, value_dim, DEVICE, g),
        A_log=randn(heads) * 0.5,
        dt_bias=randn(heads * value_dim) * 0.5,
        local_num_heads=heads,
        head_dim=value_dim,
        gate_lower_bound=-5.0,
    )


def _make_context(seed=400):
    layer = _make_layer(seed=seed)
    ctx = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=SPEC_QUERY_LEN, max_num_reqs=MAX_REQS, backend="triton"
    )
    return ctx, layer


def _verify_inputs(heads, key_dim, value_dim, spec_q, batch, seed):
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


def _verify(layer, q, k, v, raw_g, raw_beta, state_indices, qsl):
    # No explicit plan, exactly as the model calls it: the wrapper looks the
    # staged buffers up through the context registry, and an unstaged
    # context (the reference side) stays on the stock path.
    records = layer.recoverssm_records
    return kda_recoverssm_verify(
        q, k, v, raw_g, raw_beta,
        layer.A_log.reshape(-1),
        layer.dt_bias,
        layer.gate_lower_bound,
        layer.kv_cache[1],
        records.correction,
        records.key_gate,
        qsl,
        state_indices,
        SPEC_QUERY_LEN,
        decay_cache=records.decay_cache,
        normalized_key_cache=records.normalized_key_cache,
    )


@contextmanager
def _deferred_mode(deferred: bool):
    """Pin the batch threshold so the gate always (or never) trips; the
    commit reads the module constant in place, at commit time."""
    saved = recoverssm._DEFERRED_REPLAY_BATCH_THRESHOLD
    recoverssm._DEFERRED_REPLAY_BATCH_THRESHOLD = 1 if deferred else 1 << 30
    try:
        yield
    finally:
        recoverssm._DEFERRED_REPLAY_BATCH_THRESHOLD = saved


def _accepteds_slot_buffer(pattern, slots):
    """Serving indexes the acceptance buffer by request slot; mirror that."""
    buffer = torch.zeros(MAX_REQS, dtype=torch.int32, device=DEVICE)
    buffer[torch.as_tensor(slots, dtype=torch.int64, device=DEVICE)] = torch.as_tensor(
        pattern, dtype=torch.int32, device=DEVICE
    )
    return buffer


def _run_pipeline(modes, accepted_per_step):
    """Run `len(modes)` steps with the requested per-step deferral mode and
    return both pipelines' contexts, outputs and layers. Both follow the
    serving order (verify the window, then fold its acceptance) on identical
    inputs. The deferred pipeline routes records through non-identity request
    slots and folds the previous step's pending lens inside its verify; the
    stock pipeline writes records by batch row and commits each fold right
    after its verify."""
    batch = 2
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
    # Non-identity slots: batch row 0 owns slot 2, row 1 owns slot 0.
    request_indices = torch.tensor([2, 0], dtype=torch.int32, device=DEVICE)
    qsl = torch.tensor([0, SPEC_QUERY_LEN, 2 * SPEC_QUERY_LEN], dtype=torch.int32, device=DEVICE)
    ctx, layer = _make_context(seed=400)
    ctx_ref, layer_ref = _make_context(seed=400)

    outs, outs_ref = [], []
    for step, deferred in enumerate(modes):
        accepted = accepted_per_step[step]
        q, k, v, raw_g, raw_beta = _verify_inputs(
            HEADS, KEY_DIM, VALUE_DIM, SPEC_QUERY_LEN, batch, seed=50 + step
        )
        ctx.stage_replay(batch, request_indices, state_indices, None)
        outs.append(
            _verify(layer, q, k, v, raw_g, raw_beta, state_indices, qsl).clone()
        )
        with _deferred_mode(deferred):
            ctx.commit(
                num_accepted_tokens=_accepteds_slot_buffer(
                    accepted.tolist(), request_indices.tolist()
                ),
                state_indices=state_indices,
                query_start_loc=qsl,
                request_indices=request_indices,
            )

        outs_ref.append(
            _verify(layer_ref, q, k, v, raw_g, raw_beta, state_indices, qsl).clone()
        )
        # The reference never stages a plan, so its commit stays pure stock.
        ctx_ref.commit(
            num_accepted_tokens=accepted,
            state_indices=state_indices,
            query_start_loc=qsl,
        )

    torch.npu.synchronize()
    return ctx, ctx_ref, layer, layer_ref, outs, outs_ref


def _accepteds(patterns):
    return [torch.tensor(p, dtype=torch.int32, device=DEVICE) for p in patterns]


def test_deferred_steady_matches_stock():
    """A low-acceptance stretch defers every step (the pending lens folds
    inside the next verify) and still matches the stock pipeline; the final
    immediate step is the hybrid that catches the last pending lens up."""
    ctx, ctx_ref, layer, layer_ref, outs, outs_ref = _run_pipeline(
        modes=[True, True, True, False],
        accepted_per_step=_accepteds([[2, 1], [3, 2], [1, 1], [2, 2]]),
    )
    for step, (out, out_ref) in enumerate(zip(outs, outs_ref)):
        torch.testing.assert_close(out.double().cpu(), out_ref.double().cpu(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        layer.kv_cache[1].double().cpu(), layer_ref.kv_cache[1].double().cpu(),
        rtol=1e-3, atol=1e-3,
    )
    print("[PASS] deferred steady state matches the stock pipeline")


@pytest.mark.parametrize(
    "modes",
    [[True, False], [True, True, False, False], [False, True, False], [False, False, True, False]],
)
def test_mode_transitions_match_stock(modes):
    """Deferred→immediate flips yield a hybrid step (the pending lens folds in
    the verify, the step's own tokens fold in the commit); immediate→deferred
    flips are free (nothing pending). Every pattern matches the stock
    pipeline step by step."""
    ctx, ctx_ref, layer, layer_ref, outs, outs_ref = _run_pipeline(
        modes=modes,
        accepted_per_step=_accepteds([[2, 1]] * len(modes)),
    )
    for step, (out, out_ref) in enumerate(zip(outs, outs_ref)):
        torch.testing.assert_close(out.double().cpu(), out_ref.double().cpu(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        layer.kv_cache[1].double().cpu(), layer_ref.kv_cache[1].double().cpu(),
        rtol=1e-3, atol=1e-3,
    )
    print(f"[PASS] mode transitions {modes} match the stock pipeline")


def test_pure_spec_identity_mapping():
    """Pure speculative steps carry no request mapping (upstream builds it
    only for mixed steps): the batch row is then the request slot — the same
    identity the plan kernel applies — and the deferral must work unchanged."""
    ctx, _ = _make_context()
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
    qsl = torch.tensor([0, SPEC_QUERY_LEN, 2 * SPEC_QUERY_LEN], dtype=torch.int32, device=DEVICE)
    accepted = torch.tensor([2, 1], dtype=torch.int32, device=DEVICE)

    ctx.stage_replay(2, None, state_indices, None)
    with _deferred_mode(True):
        ctx.commit(
            num_accepted_tokens=accepted,
            state_indices=state_indices,
            query_start_loc=qsl,
        )
    assert ctx.replay_pending[0].item() == 2
    assert ctx.replay_pending[1].item() == 1

    ctx.stage_replay(2, None, state_indices, None)
    assert ctx.replay_rows[:2].tolist() == [0, 1]
    assert ctx.replay_lens[:2].tolist() == [2, 1]
    print("[PASS] pure speculative steps map batch rows to request slots")


def test_owner_mismatch_drops_stale_pending():
    """A record slot reused by a request on a different checkpoint slot must
    not replay the old owner's pending count."""
    ctx, _ = _make_context()
    state_indices = torch.tensor([1], dtype=torch.int32, device=DEVICE)
    request_indices = torch.tensor([0], dtype=torch.int32, device=DEVICE)
    qsl = torch.tensor([0, SPEC_QUERY_LEN], dtype=torch.int32, device=DEVICE)
    accepted = torch.tensor([2], dtype=torch.int32, device=DEVICE)

    ctx.stage_replay(1, request_indices, state_indices, None)
    with _deferred_mode(True):
        ctx.commit(
            num_accepted_tokens=accepted,
            state_indices=state_indices,
            query_start_loc=qsl,
            request_indices=request_indices,
        )
    assert ctx.replay_pending[0].item() == 2

    # Slot 0 now maps to a request whose checkpoint lives elsewhere: the
    # owner check drops the stale count instead of replaying it.
    moved = torch.tensor([3], dtype=torch.int32, device=DEVICE)
    ctx.stage_replay(1, request_indices, moved, None)
    assert ctx.replay_lens[0].item() == 0
    # A fresh deferral under the new owner stages its own count.
    with _deferred_mode(True):
        ctx.commit(
            num_accepted_tokens=accepted,
            state_indices=moved,
            query_start_loc=qsl,
            request_indices=request_indices,
        )
    ctx.stage_replay(1, request_indices, moved, None)
    assert ctx.replay_lens[0].item() == 2
    print("[PASS] owner mismatch drops a stale pending count")


def test_absent_slot_keeps_pending():
    """A slot absent from one step's spec rows may belong to a request that
    merely did not speculatively decode this step (its chunked prefill can
    starve the decode budget): the pending count must survive to fold at its
    next verify. True departures are handled at admission, where the model
    state's hook clears a recycled slot."""
    ctx, _ = _make_context()
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
    request_indices = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    qsl = torch.tensor([0, SPEC_QUERY_LEN, 2 * SPEC_QUERY_LEN], dtype=torch.int32, device=DEVICE)
    accepted = torch.tensor([2, 1], dtype=torch.int32, device=DEVICE)

    ctx.stage_replay(2, request_indices, state_indices, None)
    with _deferred_mode(True):
        ctx.commit(
            num_accepted_tokens=accepted,
            state_indices=state_indices,
            query_start_loc=qsl,
            request_indices=request_indices,
        )
    assert ctx.replay_pending[0].item() == 2
    assert ctx.replay_pending[1].item() == 1

    # Next step only request 0 runs; request 1's count waits for its return.
    ctx.stage_replay(1, request_indices[:1], state_indices[:1], None)
    assert ctx.replay_lens[0].item() == 2
    assert ctx.replay_pending[1].item() == 1

    # Request 1 returns: its pending count folds in this step's verify.
    ctx.stage_replay(2, request_indices, state_indices, None)
    assert ctx.replay_lens[:2].tolist() == [0, 1]
    print("[PASS] an absent-but-running slot keeps its pending count")


def test_prefill_clears_recycled_slot():
    """A slot whose request prefills again (a newcomer, a resume or a
    recompute — the builder clears these rows) starts from a committed state:
    the departed owner's pending count and owner are reset, closing the hole
    where a new request repeats the departed owner's (request slot, state
    slot) pair and would otherwise fold the owner's leftover records into its
    fresh checkpoint."""
    from vllm_ascend.ops.triton.kda.recoverssm import _deferred_replay_contexts

    ctx, _ = _make_context()
    state_indices = torch.tensor([1], dtype=torch.int32, device=DEVICE)
    request_indices = torch.tensor([0], dtype=torch.int32, device=DEVICE)
    qsl = torch.tensor([0, SPEC_QUERY_LEN], dtype=torch.int32, device=DEVICE)
    accepted = torch.tensor([2], dtype=torch.int32, device=DEVICE)

    ctx.stage_replay(1, request_indices, state_indices, None)
    with _deferred_mode(True):
        ctx.commit(
            num_accepted_tokens=accepted,
            state_indices=state_indices,
            query_start_loc=qsl,
            request_indices=request_indices,
        )
    assert ctx.replay_pending[0].item() == 2

    assert any(registered is ctx for registered in _deferred_replay_contexts)
    ctx.clear_request_slots(torch.tensor([0], dtype=torch.int64, device=DEVICE))
    assert ctx.replay_pending[0].item() == 0
    assert ctx.replay_owner[0].item() == NULL_BLOCK_ID
    # A reused (slot, state) pair stages no replay lens after the prefill.
    ctx.stage_replay(1, request_indices, state_indices, None)
    assert ctx.replay_lens[0].item() == 0

    # A rebuilt context for the same layers supersedes the old registration.
    layer = _make_layer(seed=400)
    ctx_a = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=SPEC_QUERY_LEN, max_num_reqs=MAX_REQS
    )
    ctx_b = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=SPEC_QUERY_LEN, max_num_reqs=MAX_REQS
    )
    # Identity, not equality: the context dataclass compares tensors field by
    # field, so `count` across distinct contexts would be ambiguous.
    assert not any(registered is ctx_a for registered in _deferred_replay_contexts)
    assert any(registered is ctx_b for registered in _deferred_replay_contexts)
    print("[PASS] admission clears a recycled slot's pending accounting")


def test_batch_threshold_selects_mode():
    """Below the threshold the commit folds immediately (the pending replay
    stays empty); at or above it the accepted tokens move to the pending
    replay for the next verify's in-kernel fold."""
    ctx, _ = _make_context()
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
    request_indices = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    qsl = torch.tensor([0, SPEC_QUERY_LEN, 2 * SPEC_QUERY_LEN], dtype=torch.int32, device=DEVICE)
    accepted = torch.tensor([2, 1], dtype=torch.int32, device=DEVICE)

    ctx.stage_replay(2, request_indices, state_indices, None)
    with _deferred_mode(True):
        ctx.commit(
            num_accepted_tokens=accepted,
            state_indices=state_indices,
            query_start_loc=qsl,
            request_indices=request_indices,
        )
    assert ctx.last_commit_deferred
    assert ctx.replay_pending[0].item() == 2
    assert ctx.replay_pending[1].item() == 1

    # The staging consumed the counts; an immediate commit folds its own
    # tokens on the spot and leaves nothing pending.
    ctx.stage_replay(2, request_indices, state_indices, None)
    with _deferred_mode(False):
        ctx.commit(
            num_accepted_tokens=accepted,
            state_indices=state_indices,
            query_start_loc=qsl,
            request_indices=request_indices,
        )
    assert not ctx.last_commit_deferred
    assert ctx.replay_pending[:2].max().item() == 0
    print("[PASS] the batch threshold picks the commit mode")


def test_long_rows_fold_immediately():
    """Rows that accepted more than the per-row bound keep the commit path:
    the fused verify's fold costs more per token than the commit kernel's, so
    deferring a long row would cost more than the state reload it saves."""
    ctx, _ = _make_context()
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
    request_indices = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    qsl = torch.tensor([0, SPEC_QUERY_LEN, 2 * SPEC_QUERY_LEN], dtype=torch.int32, device=DEVICE)
    accepted = torch.tensor([SPEC_QUERY_LEN, 1], dtype=torch.int32, device=DEVICE)

    saved = recoverssm._DEFERRED_MAX_COMMIT_LEN
    recoverssm._DEFERRED_MAX_COMMIT_LEN = 1
    try:
        ctx.stage_replay(2, request_indices, state_indices, None)
        with _deferred_mode(True):
            ctx.commit(
                num_accepted_tokens=accepted,
                state_indices=state_indices,
                query_start_loc=qsl,
                request_indices=request_indices,
            )
    finally:
        recoverssm._DEFERRED_MAX_COMMIT_LEN = saved

    # The short row deferred into the next verify; the long row folded now.
    assert ctx.replay_pending[:2].tolist() == [0, 1]
    assert ctx.commit_lens[:2].tolist() == [SPEC_QUERY_LEN, 0]
    print("[PASS] long rows fold immediately instead of deferring")


def test_mixed_rows_match_stock():
    """A step can defer some rows and fold others on the spot: the short row's
    tokens wait for the next verify while the long row folds in its commit.
    The pipeline must still match the stock one step by step."""
    saved = recoverssm._DEFERRED_MAX_COMMIT_LEN
    recoverssm._DEFERRED_MAX_COMMIT_LEN = 1
    try:
        ctx, ctx_ref, layer, layer_ref, outs, outs_ref = _run_pipeline(
            modes=[True, True, True, False],
            accepted_per_step=_accepteds([[2, 1], [2, 1], [2, 1], [2, 1]]),
        )
    finally:
        recoverssm._DEFERRED_MAX_COMMIT_LEN = saved
    for step, (out, out_ref) in enumerate(zip(outs, outs_ref)):
        torch.testing.assert_close(out.double().cpu(), out_ref.double().cpu(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        layer.kv_cache[1].double().cpu(), layer_ref.kv_cache[1].double().cpu(),
        rtol=1e-3, atol=1e-3,
    )
    print("[PASS] mixed immediate/deferred rows match the stock pipeline")


def test_stage_replay_resets_the_row_tail():
    """Batch rows padded past this step's spec rows must stage no record
    slot: the verify grid still covers them, and a stale slot would fold a
    departed request's records into an unrelated checkpoint."""
    ctx, _ = _make_context()
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
    request_indices = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    qsl = torch.tensor([0, SPEC_QUERY_LEN, 2 * SPEC_QUERY_LEN], dtype=torch.int32, device=DEVICE)
    accepted = torch.tensor([2, 1], dtype=torch.int32, device=DEVICE)

    ctx.stage_replay(2, request_indices, state_indices, None)
    with _deferred_mode(True):
        ctx.commit(
            num_accepted_tokens=accepted,
            state_indices=state_indices,
            query_start_loc=qsl,
            request_indices=request_indices,
        )

    # The next step stages one row; the other row's slot must not survive.
    ctx.stage_replay(1, request_indices[:1], state_indices[:1], None)
    assert ctx.replay_rows.tolist() == [0, -1, -1, -1, -1, -1, -1, -1]
    assert ctx.replay_lens.tolist() == [2, 0, 0, 0, 0, 0, 0, 0]
    print("[PASS] staging resets the padded row tail")


def test_stage_replay_copies_the_eager_mask():
    """The builder's host-side boundary mask marks rows that must keep the
    commit path; the rest of the buffer stays zero so no stale row defers."""
    ctx, _ = _make_context()
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
    request_indices = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    eager = torch.tensor([1, 0], dtype=torch.int32)

    ctx.stage_replay(2, request_indices, state_indices, eager)
    torch.npu.synchronize()
    assert ctx.replay_eager.tolist() == [1, 0, 0, 0, 0, 0, 0, 0]
    print("[PASS] staging copies the eager boundary mask")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
