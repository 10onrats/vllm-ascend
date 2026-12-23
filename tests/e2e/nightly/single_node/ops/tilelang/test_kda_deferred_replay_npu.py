# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deferred RecoverSSM commit folds must reproduce the stock pipeline.

The deferred mode moves the accepted-token fold out of the commit kernel
into the next step's TileLang fused verify kernel (which loads the
checkpoint anyway). The plan is ``KDADeferredReplay`` in
``vllm_ascend.ops.tilelang.kimi.kda_recoverssm``; the commit context in
``vllm_ascend.ops.triton.kda.recoverssm`` only applies it. These tests
drive the serving sequence per speculative step — the builder's
``stage``, the verify wrapper's plan injection (called without
explicit plan arguments, exactly as the model does) and the gated commit —
and require:

    1. every deferral pattern (steady, deferred→immediate hybrid flips,
       immediate→deferred) to match the stock commit-then-verify pipeline
       step by step
    2. the steady pattern to match an independent FP64 recurrence
    3. pure speculative steps to map batch rows to request slots
    4. an owner mismatch to drop a stale pending count
    5. a merely absent slot to keep its pending count
    6. a prefilled slot to clear its deferred accounting
    7. an eager row to keep the commit on the stock path
    8. a row reorder to keep each request's pending count
    9. a large batch to defer and fold like a small one

The deferred pipeline routes records through non-identity request slots
and feeds its commit a slot-indexed acceptance buffer, as serving does.
Every multi-step pipeline ends on an immediate (hybrid) step so the final
checkpoints agree: a deferred step's accepted tokens sit in the pending
lens until the next step's verify folds them.
"""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("tilelang.ascend")

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first  # noqa: E402
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID  # noqa: E402
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager  # noqa: E402

import vllm_ascend.ops.tilelang.kimi.kda_recoverssm as tilelang_verify  # noqa: E402
import vllm_ascend.ops.triton.kda.recoverssm as recoverssm_module  # noqa: E402
from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_kda_recoverssm_npu import (  # noqa: E402
    assert_accuracy,
    reference,
)
from vllm_ascend.device.device_config import is_950  # noqa: E402
from vllm_ascend.ops.tilelang import HAS_TILELANG  # noqa: E402
from vllm_ascend.ops.tilelang.kimi.kda_recoverssm import kda_recoverssm_verify  # noqa: E402
from vllm_ascend.ops.triton.kda.recoverssm import KDARecoverSSMCommitContext  # noqa: E402

HEADS = 4
DIM = 128
SPEC_QUERY_LEN = 4
NUM_BLOCKS = 16
MAX_REQS = 8

pytestmark = [
    pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950"),
    pytest.mark.skip_global_cleanup,
]


@pytest.fixture(scope="module", autouse=True)
def worker_workspace():
    torch.npu.set_device(0)
    reset_workspace_manager()
    init_workspace_manager(torch.device("npu", 0))
    yield
    torch.npu.synchronize()
    reset_workspace_manager()


def _npuskip():
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")


def _make_layer(seed=0, num_records=MAX_REQS, num_blocks=NUM_BLOCKS):
    """A KDA layer with house-scale shapes and deterministic caches."""
    g = torch.Generator(device="npu").manual_seed(seed)

    def randn(*shape, dtype=torch.float32):
        return torch.randn(*shape, device="npu", generator=g, dtype=dtype)

    conv_len = SPEC_QUERY_LEN + 2
    conv = randn(num_blocks, 3 * HEADS * DIM, conv_len, dtype=torch.bfloat16)
    conv_state = conv if is_conv_state_dim_first() else conv.transpose(-1, -2).contiguous()
    checkpoint = randn(num_blocks, HEADS, DIM, DIM) * 0.1
    correction = randn(num_records, HEADS, SPEC_QUERY_LEN, DIM)
    kg = randn(num_records, HEADS, SPEC_QUERY_LEN, 2 * DIM, dtype=torch.bfloat16)
    decay, normalized_key = recoverssm_module.allocate_kda_verify_caches(kg)
    return SimpleNamespace(
        kv_cache=(conv_state, checkpoint),
        recoverssm_records=SimpleNamespace(
            correction=correction,
            key_gate=kg,
            decay_cache=decay,
            normalized_key_cache=normalized_key,
        ),
        A_log=randn(HEADS) * 0.5,
        dt_bias=randn(HEADS * DIM) * 0.5,
        local_num_heads=HEADS,
        head_dim=DIM,
        gate_lower_bound=-5.0,
    )


def _bind_fused_verify(layer):
    # Bind the TileLang fused verify to this layer's caches; kernels compile
    # lazily on the first launch of each (batch, replay) key.
    tilelang_verify.prepare_kda_verify([layer])
    tilelang_verify.register_kda_verify({"layer": layer}, warmup=False)
    owner = getattr(layer.recoverssm_records.correction, tilelang_verify.VERIFY_OWNER_ATTRIBUTE)
    if owner is None or owner.kernel is None:
        raise RuntimeError("TileLang KDA verify rejected the test layer's layout")
    return layer


def _make_context(seed=0):
    layer = _bind_fused_verify(_make_layer(seed=seed))
    context = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=SPEC_QUERY_LEN, max_num_reqs=MAX_REQS
    )
    return context, layer


def _verify_inputs(seed, batch):
    g = torch.Generator(device="npu").manual_seed(seed)
    tokens = batch * SPEC_QUERY_LEN

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="npu", generator=g, dtype=dtype)

    return (
        randn(1, tokens, HEADS, DIM),
        randn(1, tokens, HEADS, DIM),
        randn(1, tokens, HEADS, DIM),
        randn(1, tokens, HEADS, DIM),
        randn(1, tokens, HEADS),
    )


def _verify(layer, q, k, v, raw_g, raw_beta, state_indices, query_start_loc):
    # No explicit plan arguments, exactly as the model calls it: the wrapper
    # looks the staged plan up through the context registry, and an unstaged
    # context (the reference pipeline's) stays on the stock path.
    records = layer.recoverssm_records
    return kda_recoverssm_verify(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        layer.A_log.reshape(-1),
        layer.dt_bias,
        layer.gate_lower_bound,
        layer.kv_cache[1],
        records.correction,
        records.key_gate,
        query_start_loc,
        state_indices,
        SPEC_QUERY_LEN,
        decay_cache=records.decay_cache,
        normalized_key_cache=records.normalized_key_cache,
    )


def _stage(plan, num_rows, request_indices, state_indices, deferred):
    """Stage a step: ``None`` defers every row's commit to the next verify,
    an all-ones mask keeps every row on the immediate commit path, and a
    per-row mask splits the two (the verify still folds the pending lens)."""
    if isinstance(deferred, torch.Tensor):
        eager = deferred
    else:
        eager = None if deferred else torch.ones(num_rows, dtype=torch.int32, device="npu")
    plan.stage(num_rows, request_indices, state_indices, eager)


def _slot_buffer(pattern, slots):
    """Serving indexes the acceptance buffer by request slot; mirror that."""
    buffer = torch.zeros(MAX_REQS, dtype=torch.int32, device="npu")
    buffer[torch.as_tensor(slots, dtype=torch.int64, device="npu")] = torch.as_tensor(
        pattern, dtype=torch.int32, device="npu"
    )
    return buffer


def _run_steps(modes, accepted_per_step):
    """Run both pipelines over identical steps and return both layers and
    per-step outputs. The deferred pipeline routes records through
    non-identity request slots (batch row 0 owns slot 2, row 1 owns slot 0)
    and folds each step's acceptance into the next verify; the stock
    pipeline writes records by batch row and commits right after each
    verify."""
    _npuskip()
    batch = 2
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device="npu")
    request_indices = torch.tensor([2, 0], dtype=torch.int32, device="npu")
    query_start_loc = torch.tensor(
        [0, SPEC_QUERY_LEN, 2 * SPEC_QUERY_LEN], dtype=torch.int32, device="npu"
    )
    context, layer = _make_context(seed=400)
    context_ref, layer_ref = _make_context(seed=400)

    outputs, outputs_ref = [], []
    for step, deferred in enumerate(modes):
        accepted = accepted_per_step[step]
        inputs = _verify_inputs(seed=50 + step, batch=batch)
        _stage(context.deferred_replay, batch, request_indices, state_indices, deferred)
        outputs.append(_verify(layer, *inputs, state_indices, query_start_loc).clone())
        context.commit(
            num_accepted_tokens=_slot_buffer(accepted.tolist(), request_indices.tolist()),
            state_indices=state_indices,
            query_start_loc=query_start_loc,
            request_indices=request_indices,
        )
        # The reference never stages a plan, so its commit stays pure stock.
        outputs_ref.append(_verify(layer_ref, *inputs, state_indices, query_start_loc).clone())
        context_ref.commit(
            num_accepted_tokens=torch.as_tensor(accepted, dtype=torch.int32, device="npu"),
            state_indices=state_indices,
            query_start_loc=query_start_loc,
        )
    torch.npu.synchronize()
    return layer, layer_ref, outputs, outputs_ref


def _accepted(patterns):
    return [torch.tensor(p, dtype=torch.int32, device="npu") for p in patterns]


@pytest.mark.parametrize(
    "modes",
    [
        [True, True, True, False],
        [True, False],
        [True, True, False, False],
        [False, True, False],
        [False, False, True, False],
    ],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_deferred_steps_match_stock_pipeline(modes):
    """Every deferral pattern matches the stock pipeline step by step; the
    deferred→immediate flip is a hybrid step (the verify still folds the
    pending lens, then the commit folds its own) and the immediate→deferred
    flip is free (nothing pending)."""
    layer, layer_ref, outputs, outputs_ref = _run_steps(
        modes=modes, accepted_per_step=_accepted([[2, 1]] * len(modes))
    )
    for step, (out, out_ref) in enumerate(zip(outputs, outputs_ref)):
        # Same arithmetic through two kernel arrangements: the deferred fold
        # must reproduce the stock pipeline bit-for-bit on the bf16 output
        # and within 1e-5 on the fp32 checkpoint (the live-engine check
        # measured zero logprob drift).
        torch.testing.assert_close(out.float(), out_ref.float(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(layer.kv_cache[1], layer_ref.kv_cache[1], rtol=1e-5, atol=1e-5)


@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_per_row_eager_matches_stock_pipeline():
    """A per-row mask commits the eager rows now and defers the rest; every
    step's output matches the stock path and a closing all-eager step
    flushes the deferred rows to the same checkpoint."""
    mask = torch.tensor([1, 0], dtype=torch.int32, device="npu")
    layer, layer_ref, outputs, outputs_ref = _run_steps(
        modes=[mask, mask, False], accepted_per_step=_accepted([[2, 1]] * 3)
    )
    for out, out_ref in zip(outputs, outputs_ref):
        torch.testing.assert_close(out.float(), out_ref.float(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(layer.kv_cache[1], layer_ref.kv_cache[1], rtol=1e-5, atol=1e-5)


@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_deferred_pipeline_matches_fp64_reference(record_property):
    """A steady deferred stretch matches an independent FP64 recurrence:
    each step's verify output and the final committed checkpoint (caught up
    by the closing immediate step) agree with the golden chain."""
    _npuskip()
    torch.manual_seed(61567)
    batch = 2
    blocks = [1, 2]
    starts = [0, SPEC_QUERY_LEN, 2 * SPEC_QUERY_LEN]
    state_indices = torch.tensor(blocks, dtype=torch.int32, device="npu")
    request_indices = torch.tensor([2, 0], dtype=torch.int32, device="npu")
    query_start_loc = torch.tensor(starts, dtype=torch.int32, device="npu")
    accepted_steps = _accepted([[2, 1], [3, 2], [1, 1], [2, 2]])
    context, layer = _make_context(seed=400)
    golden_state = layer.kv_cache[1].clone().to(device="cpu", dtype=torch.float64)

    for step, deferred in enumerate([True, True, True, False]):
        inputs = _verify_inputs(seed=50 + step, batch=batch)
        expected_out, golden_state, _ = reference(
            *inputs,
            layer.A_log.reshape(-1),
            layer.dt_bias,
            layer.gate_lower_bound,
            golden_state,
            starts,
            blocks,
            accepted_steps[step].tolist(),
        )
        _stage(context.deferred_replay, batch, request_indices, state_indices, deferred)
        output = _verify(layer, *inputs, state_indices, query_start_loc)
        assert_accuracy(output, expected_out, record_property, f"step{step}/verify")
        # Retain the stronger regression checks alongside the common criteria,
        # at the tolerances the stock pipeline's nightly holds them to.
        torch.testing.assert_close(output.cpu().float(), expected_out.to(output.dtype).float(), atol=1e-4, rtol=2e-4)
        context.commit(
            num_accepted_tokens=_slot_buffer(
                accepted_steps[step].tolist(), request_indices.tolist()
            ),
            state_indices=state_indices,
            query_start_loc=query_start_loc,
            request_indices=request_indices,
        )
    assert_accuracy(layer.kv_cache[1], golden_state, record_property, "final_checkpoint")
    torch.testing.assert_close(layer.kv_cache[1].cpu(), golden_state.to(layer.kv_cache[1].dtype), atol=2e-6, rtol=2e-5)


@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_pure_spec_identity_mapping():
    """Pure speculative steps carry no request mapping (upstream builds it
    only for mixed steps): the batch row is then the request slot — the
    same identity the plan kernel applies — and the deferral works
    unchanged."""
    _npuskip()
    context, _ = _make_context()
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device="npu")
    query_start_loc = torch.tensor(
        [0, SPEC_QUERY_LEN, 2 * SPEC_QUERY_LEN], dtype=torch.int32, device="npu"
    )
    accepted = torch.tensor([2, 1], dtype=torch.int32, device="npu")

    context.deferred_replay.stage(2, None, state_indices, None)
    context.commit(
        num_accepted_tokens=accepted,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
    )
    assert context.deferred_replay.pending[0].item() == 2
    assert context.deferred_replay.pending[1].item() == 1

    context.deferred_replay.stage(2, None, state_indices, None)
    assert context.deferred_replay.rows[:2].tolist() == [0, 1]
    assert context.deferred_replay.lens[:2].tolist() == [2, 1]


@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_owner_mismatch_drops_stale_pending():
    """A record slot reused by a request on a different checkpoint slot
    must not replay the old owner's pending count."""
    _npuskip()
    context, _ = _make_context()
    state_indices = torch.tensor([1], dtype=torch.int32, device="npu")
    request_indices = torch.tensor([0], dtype=torch.int32, device="npu")
    query_start_loc = torch.tensor([0, SPEC_QUERY_LEN], dtype=torch.int32, device="npu")
    accepted = torch.tensor([2], dtype=torch.int32, device="npu")

    context.deferred_replay.stage(1, request_indices, state_indices, None)
    context.commit(
        num_accepted_tokens=accepted,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        request_indices=request_indices,
    )
    assert context.deferred_replay.pending[0].item() == 2

    # Slot 0 now maps to a request whose checkpoint lives elsewhere: the
    # owner check drops the stale count instead of replaying it.
    moved = torch.tensor([3], dtype=torch.int32, device="npu")
    context.deferred_replay.stage(1, request_indices, moved, None)
    assert context.deferred_replay.lens[0].item() == 0
    # A fresh deferral under the new owner stages its own count.
    context.commit(
        num_accepted_tokens=accepted,
        state_indices=moved,
        query_start_loc=query_start_loc,
        request_indices=request_indices,
    )
    context.deferred_replay.stage(1, request_indices, moved, None)
    assert context.deferred_replay.lens[0].item() == 2


@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_row_reorder_preserves_pending():
    """A continuing request that moves to another batch row between the
    deferring commit and the next verify still folds its pending tokens.

    Pure speculative steps carry no request mapping, so the batch row used to
    be the record slot: once the rows shifted, the lookup read another row's
    slot and the owner check dropped the count instead of finding the
    original one."""
    _npuskip()
    batch = 2
    query_start_loc = torch.tensor(
        [0, SPEC_QUERY_LEN, 2 * SPEC_QUERY_LEN], dtype=torch.int32, device="npu"
    )
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device="npu")
    request_indices = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    accepted = torch.tensor([2, 1], dtype=torch.int32, device="npu")
    context, layer = _make_context(seed=600)
    context_ref, layer_ref = _make_context(seed=600)

    # Step 1: both rows defer, so the counts land on record slots 0 and 1.
    inputs = _verify_inputs(seed=51, batch=batch)
    context.deferred_replay.stage(batch, request_indices, state_indices, None)
    output = _verify(layer, *inputs, state_indices, query_start_loc).clone()
    context.commit(
        num_accepted_tokens=_slot_buffer(accepted.tolist(), request_indices.tolist()),
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        request_indices=request_indices,
    )
    output_ref = _verify(layer_ref, *inputs, state_indices, query_start_loc).clone()
    context_ref.commit(
        num_accepted_tokens=accepted,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
    )
    torch.testing.assert_close(output.float(), output_ref.float(), rtol=1e-5, atol=1e-5)

    # Step 2: the request on checkpoint 2 moves to row 0. A pure speculative
    # step has no request mapping, so the row-keyed lookup would have read
    # slot 0 for row 0 and dropped the count that belongs to checkpoint 2.
    moved_states = torch.tensor([2, 1], dtype=torch.int32, device="npu")
    context.deferred_replay.stage(batch, None, moved_states, None)
    assert context.deferred_replay.rows[:batch].tolist() == [1, 0]
    assert context.deferred_replay.lens[:batch].tolist() == [1, 2]

    inputs = _verify_inputs(seed=52, batch=batch)
    output = _verify(layer, *inputs, moved_states, query_start_loc).clone()
    context.commit(
        num_accepted_tokens=accepted,
        state_indices=moved_states,
        query_start_loc=query_start_loc,
    )
    output_ref = _verify(layer_ref, *inputs, moved_states, query_start_loc).clone()
    context_ref.commit(
        num_accepted_tokens=accepted,
        state_indices=moved_states,
        query_start_loc=query_start_loc,
    )
    torch.testing.assert_close(output.float(), output_ref.float(), rtol=1e-5, atol=1e-5)

    # Step 2 deferred again: its records went to the replayed rows [1, 0],
    # so the new pending counts must be keyed by those rows. Keying them by
    # the requests' own slots would pair a count with another row's records.
    assert context.deferred_replay.pending[:batch].tolist() == [1, 2]

    # Step 3: another pure speculative step folds step 2's tokens through the
    # same moved rows, then commits its own tokens at once (an eager row),
    # so the state catches up with the reference.
    _stage(context.deferred_replay, batch, None, moved_states, False)
    assert context.deferred_replay.rows[:batch].tolist() == [1, 0]
    assert context.deferred_replay.lens[:batch].tolist() == [2, 1]
    inputs = _verify_inputs(seed=53, batch=batch)
    output = _verify(layer, *inputs, moved_states, query_start_loc).clone()
    context.commit(
        num_accepted_tokens=accepted,
        state_indices=moved_states,
        query_start_loc=query_start_loc,
    )
    output_ref = _verify(layer_ref, *inputs, moved_states, query_start_loc).clone()
    context_ref.commit(
        num_accepted_tokens=accepted,
        state_indices=moved_states,
        query_start_loc=query_start_loc,
    )
    torch.testing.assert_close(output.float(), output_ref.float(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(layer.kv_cache[1], layer_ref.kv_cache[1], rtol=1e-5, atol=1e-5)


@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_absent_slot_keeps_pending():
    """A slot absent from one step's spec rows may belong to a request that
    merely did not speculatively decode this step: the pending count must
    survive to fold at its next verify. True departures are handled at
    admission, where the builder clears a recycled slot."""
    _npuskip()
    context, _ = _make_context()
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device="npu")
    request_indices = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    query_start_loc = torch.tensor(
        [0, SPEC_QUERY_LEN, 2 * SPEC_QUERY_LEN], dtype=torch.int32, device="npu"
    )
    accepted = torch.tensor([2, 1], dtype=torch.int32, device="npu")

    context.deferred_replay.stage(2, request_indices, state_indices, None)
    context.commit(
        num_accepted_tokens=accepted,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        request_indices=request_indices,
    )
    assert context.deferred_replay.pending[0].item() == 2
    assert context.deferred_replay.pending[1].item() == 1

    # Next step only request 0 runs; request 1's count waits for its return.
    context.deferred_replay.stage(1, request_indices[:1], state_indices[:1], None)
    assert context.deferred_replay.lens[0].item() == 2
    assert context.deferred_replay.pending[1].item() == 1

    # Request 1 returns: its pending count folds in this step's verify.
    context.deferred_replay.stage(2, request_indices, state_indices, None)
    assert context.deferred_replay.lens[:2].tolist() == [0, 1]


@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_prefill_clears_recycled_slot():
    """A slot whose request prefills again (a newcomer, a resume or a
    recompute — the builder clears these rows) starts from a committed
    state: the departed owner's pending count and owner are reset, closing
    the hole where a newcomer reuses the departed owner's checkpoint slot
    and would otherwise fold the owner's leftover records into its fresh
    checkpoint."""
    _npuskip()
    context, _ = _make_context()
    state_indices = torch.tensor([1], dtype=torch.int32, device="npu")
    request_indices = torch.tensor([0], dtype=torch.int32, device="npu")
    query_start_loc = torch.tensor([0, SPEC_QUERY_LEN], dtype=torch.int32, device="npu")
    accepted = torch.tensor([2], dtype=torch.int32, device="npu")

    context.deferred_replay.stage(1, request_indices, state_indices, None)
    context.commit(
        num_accepted_tokens=accepted,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        request_indices=request_indices,
    )
    assert context.deferred_replay.pending[0].item() == 2

    assert any(registered is context for registered in recoverssm_module._commit_contexts)
    context.deferred_replay.clear_request_slots(torch.tensor([1], dtype=torch.int64, device="npu"))
    assert context.deferred_replay.pending[0].item() == 0
    assert context.deferred_replay.owner[0].item() == NULL_BLOCK_ID
    # A reused (slot, state) pair stages no replay lens after the prefill.
    context.deferred_replay.stage(1, request_indices, state_indices, None)
    assert context.deferred_replay.lens[0].item() == 0

    # A rebuilt context supersedes the old registration even when the layer's
    # caches were replaced: the old context must leave the registry, or it
    # keeps the retired device tensors alive for the rest of the run.
    layer = _make_layer(seed=400)
    context_a = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=SPEC_QUERY_LEN, max_num_reqs=MAX_REQS
    )
    retired_checkpoint = layer.kv_cache[1]
    retired_ref = weakref.ref(retired_checkpoint)
    layer.kv_cache = (layer.kv_cache[0].clone(), layer.kv_cache[1].clone())
    context_b = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=SPEC_QUERY_LEN, max_num_reqs=MAX_REQS
    )
    registry = recoverssm_module._commit_contexts
    # Identity, not equality: the context dataclass compares tensors field by
    # field, so `in`/`count` across distinct contexts would be ambiguous.
    assert not any(registered is context_a for registered in registry)
    assert any(registered is context_b for registered in registry)
    del context_a, retired_checkpoint
    gc.collect()
    assert retired_ref() is None


@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_eager_rows_commit_immediately():
    """A staged step with no eager mask defers: the accepted tokens move to
    the pending replay for the next verify's in-kernel fold. An all-eager
    mask keeps the commit on the stock path, which folds its own tokens on
    the spot and leaves nothing pending."""
    _npuskip()
    context, _ = _make_context()
    state_indices = torch.tensor([1, 2], dtype=torch.int32, device="npu")
    request_indices = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    query_start_loc = torch.tensor(
        [0, SPEC_QUERY_LEN, 2 * SPEC_QUERY_LEN], dtype=torch.int32, device="npu"
    )
    accepted = torch.tensor([2, 1], dtype=torch.int32, device="npu")

    context.deferred_replay.stage(2, request_indices, state_indices, None)
    context.commit(
        num_accepted_tokens=accepted,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        request_indices=request_indices,
    )
    assert context.deferred_replay.pending[0].item() == 2
    assert context.deferred_replay.pending[1].item() == 1

    # The staging consumed the counts; an eager commit folds its own tokens
    # on the spot and leaves nothing pending.
    _stage(context.deferred_replay, 2, request_indices, state_indices, False)
    context.commit(
        num_accepted_tokens=accepted,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        request_indices=request_indices,
    )
    assert context.deferred_replay.pending[:2].max().item() == 0


@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_large_batch_defers_and_folds():
    """Every batch size defers: a 32-row step (the former batch threshold)
    moves all 32 accepted tokens to the pending replay, and the next verify
    folds them. The last active row's accepted state is compared with a
    reference that folded the same tokens immediately."""
    _npuskip()
    batch_size = 32
    # Records and state pages both need to cover the batch: the commit
    # indexes records by request slot and checkpoints by state slot.
    layer = _make_layer(seed=500, num_records=batch_size + 1, num_blocks=batch_size + 1)
    layer_ref = _make_layer(seed=500, num_records=batch_size + 1, num_blocks=batch_size + 1)
    _bind_fused_verify(layer)
    _bind_fused_verify(layer_ref)
    # The shared MAX_REQS-sized contexts cannot hold the batch; it needs a
    # context allocated for it.
    context = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=SPEC_QUERY_LEN, max_num_reqs=batch_size + 1
    )
    context_ref = KDARecoverSSMCommitContext.create(
        [layer_ref], spec_query_len=SPEC_QUERY_LEN, max_num_reqs=batch_size + 1
    )
    state_indices = torch.arange(1, batch_size + 1, dtype=torch.int32, device="npu")
    request_indices = torch.arange(batch_size, dtype=torch.int32, device="npu")
    query_start_loc = torch.arange(
        0,
        (batch_size + 1) * SPEC_QUERY_LEN,
        SPEC_QUERY_LEN,
        dtype=torch.int32,
        device="npu",
    )
    accepted = torch.ones(batch_size, dtype=torch.int32, device="npu")

    # Both pipelines verify the same window into their own records.
    inputs = _verify_inputs(seed=510, batch=batch_size)
    _verify(layer, *inputs, state_indices, query_start_loc)
    _verify(layer_ref, *inputs, state_indices, query_start_loc)
    context.deferred_replay.stage(batch_size, request_indices, state_indices, None)
    _stage(context_ref.deferred_replay, batch_size, request_indices, state_indices, False)
    context.commit(
        num_accepted_tokens=accepted,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        request_indices=request_indices,
    )
    context_ref.commit(
        num_accepted_tokens=accepted,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        request_indices=request_indices,
    )
    pending = context.deferred_replay.pending[:batch_size]
    # state_indices is arange(1, batch_size + 1), so the last active row
    # owns checkpoint page batch_size.
    last_state = batch_size
    # Every request row deferred exactly its one accepted token.
    assert bool((pending == 1).all().item())
    # Nothing is folded yet, so the last active row still differs from the
    # reference that committed immediately.
    assert not torch.equal(layer.kv_cache[1][last_state], layer_ref.kv_cache[1][last_state])
    # The deferred fold lands on the next verify, and the last active row
    # must end in the same accepted state as the reference.
    context.deferred_replay.stage(batch_size, request_indices, state_indices, None)
    _stage(context_ref.deferred_replay, batch_size, request_indices, state_indices, False)
    _verify(layer, *inputs, state_indices, query_start_loc)
    _verify(layer_ref, *inputs, state_indices, query_start_loc)
    torch.testing.assert_close(
        layer.kv_cache[1][last_state],
        layer_ref.kv_cache[1][last_state],
        rtol=1e-5,
        atol=1e-5,
    )
