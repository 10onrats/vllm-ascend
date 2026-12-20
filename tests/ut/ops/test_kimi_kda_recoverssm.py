# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts for request-indexed RecoverSSM records."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.tilelang.kimi import kda_recoverssm as tilelang_verify
from vllm_ascend.ops.triton.kda import recoverssm


class RecordingKernel:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def make_layer(*, pages=11, rows=4, heads=2, dim=4, capacity=4):
    conv = torch.zeros(pages, 3 * heads * dim, capacity + 2, dtype=torch.bfloat16)
    state = torch.zeros(pages, heads, dim, dim)
    correction = torch.zeros(rows, heads, capacity, dim)
    key_gate = torch.zeros(rows, heads, capacity, 2 * dim, dtype=torch.bfloat16)
    decay_cache, normalized_key_cache = recoverssm.allocate_kda_verify_caches(key_gate)
    records = SimpleNamespace(
        correction=correction, key_gate=key_gate, decay_cache=decay_cache, normalized_key_cache=normalized_key_cache
    )
    return SimpleNamespace(
        kv_cache=(conv, state),
        recoverssm_records=records,
        A_log=torch.zeros(heads),
        dt_bias=torch.zeros(heads * dim),
        gate_lower_bound=-5.0,
        local_num_heads=heads,
        head_dim=dim,
    )


@pytest.fixture(autouse=True)
def device_helpers(monkeypatch):
    monkeypatch.setattr(
        recoverssm,
        "triton",
        SimpleNamespace(next_power_of_2=lambda x: 1 << (x - 1).bit_length(), cdiv=lambda x, y: (x + y - 1) // y),
    )
    monkeypatch.setattr(recoverssm, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(recoverssm, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(recoverssm, "is_950", lambda: False)
    monkeypatch.setattr(recoverssm, "get_ub_size_bytes", lambda: 192 * 1024)


def test_context_binds_request_records_and_detects_rebinding():
    layers = [make_layer() for _ in range(2)]
    context = recoverssm.KDARecoverSSMCommitContext.create(layers, spec_query_len=4, max_num_reqs=4)
    assert context.is_bound_to(layers)
    assert context.correction_caches[0] is layers[0].recoverssm_records.correction
    assert context.decay_base_addrs.tolist() == [layer.recoverssm_records.decay_cache.data_ptr() for layer in layers]
    assert context.normalized_key_base_addrs.tolist() == [
        layer.recoverssm_records.normalized_key_cache.data_ptr() for layer in layers
    ]
    old = layers[0].kv_cache
    layers[0].kv_cache = (old[0].clone(), *old[1:])
    assert not context.is_bound_to(layers)
    layers[0].kv_cache = old
    layers[0].recoverssm_records.key_gate = layers[0].recoverssm_records.key_gate.clone()
    assert not context.is_bound_to(layers)


def test_deferred_replay_ready_needs_a_bound_kernel_on_every_layer(monkeypatch):
    layers = [make_layer() for _ in range(2)]
    monkeypatch.setattr(recoverssm, "HAS_TILELANG", True)
    monkeypatch.setattr(tilelang_verify, "HAS_TILELANG", True)
    monkeypatch.setattr(tilelang_verify, "is_950", lambda: False)
    context = recoverssm.KDARecoverSSMCommitContext.create(layers, spec_query_len=4, max_num_reqs=4)
    plan = context.deferred_replay
    assert plan is not None
    assert not plan.ready

    monkeypatch.setattr(tilelang_verify, "is_950", lambda: True)
    assert not plan.ready

    for correction in context.correction_caches:
        setattr(correction, tilelang_verify.VERIFY_OWNER_ATTRIBUTE, SimpleNamespace(kernel=None))
    assert not plan.ready

    # One unbound layer keeps the whole step on the stock pipeline.
    setattr(context.correction_caches[0], tilelang_verify.VERIFY_OWNER_ATTRIBUTE, SimpleNamespace(kernel=object()))
    assert not plan.ready
    setattr(context.correction_caches[1], tilelang_verify.VERIFY_OWNER_ATTRIBUTE, SimpleNamespace(kernel=object()))
    assert plan.ready


@pytest.mark.parametrize("key_gate_dtype", [torch.float16, torch.bfloat16])
def test_context_binds_normalized_key_record(monkeypatch, key_gate_dtype):
    monkeypatch.setattr(recoverssm, "is_950", lambda: True)
    layers = [make_layer(), make_layer()]
    for layer in layers:
        records = layer.recoverssm_records
        records.key_gate = records.key_gate.to(key_gate_dtype)
        records.decay_cache, records.normalized_key_cache = recoverssm.allocate_kda_verify_caches(records.key_gate)
        assert records.normalized_key_cache.shape == records.correction.shape
        assert records.normalized_key_cache.dtype == records.decay_cache.dtype == torch.bfloat16
        assert records.normalized_key_cache.data_ptr() != records.decay_cache.data_ptr()
    context = recoverssm.KDARecoverSSMCommitContext.create(layers, spec_query_len=4, max_num_reqs=4)
    assert context.decay_base_addrs.tolist() == [layer.recoverssm_records.decay_cache.data_ptr() for layer in layers]
    assert context.normalized_key_base_addrs.tolist() == [
        layer.recoverssm_records.normalized_key_cache.data_ptr() for layer in layers
    ]
    assert context.is_bound_to(layers)
    records = layers[1].recoverssm_records
    records.normalized_key_cache = records.normalized_key_cache.clone()
    assert not context.is_bound_to(layers)


def test_context_rejects_mixed_layout_and_insufficient_scratch():
    layer = make_layer()
    layer.kv_cache = (*layer.kv_cache, torch.zeros(1))
    with pytest.raises(ValueError, match="convolution and checkpoint caches"):
        recoverssm.KDARecoverSSMCommitContext.create([make_layer(), layer], spec_query_len=4, max_num_reqs=4)
    with pytest.raises(ValueError, match="record capacity"):
        recoverssm.KDARecoverSSMCommitContext.create([make_layer(rows=2)], spec_query_len=4, max_num_reqs=4)


def test_verify_accepts_raw_beta_and_request_records(monkeypatch):
    layer = make_layer()
    records = layer.recoverssm_records
    q = torch.randn(1, 5, 2, 4, dtype=torch.bfloat16)
    beta = torch.randn(1, 5, 2, dtype=q.dtype)
    offsets = torch.tensor([0, 3, 5], dtype=torch.int32)
    indices = torch.tensor([7, 3], dtype=torch.int32)
    kernel = RecordingKernel()
    monkeypatch.setattr(recoverssm, "_kda_recoverssm_verify_kernel", kernel)
    out = recoverssm.kda_recoverssm_verify(
        q,
        q,
        q,
        q,
        beta,
        layer.A_log,
        layer.dt_bias,
        -5.0,
        layer.kv_cache[1],
        records.correction,
        records.key_gate,
        offsets,
        indices,
        4,
        decay_cache=records.decay_cache,
        normalized_key_cache=records.normalized_key_cache,
    )
    assert out.shape == q.shape
    assert len(kernel.calls) == 1
    assert kernel.calls[0][1][4] is beta


def test_commit_launches_for_request_records(monkeypatch):
    context = recoverssm.KDARecoverSSMCommitContext.create([make_layer()], spec_query_len=4, max_num_reqs=4)
    plan, compact = Mock(), Mock()
    commit = RecordingKernel()
    monkeypatch.setattr(recoverssm, "prepare_commit_plan", plan)
    monkeypatch.setattr(recoverssm, "compact_conv_state", compact)
    monkeypatch.setattr(recoverssm, "_commit_kda_state_kernel", commit)
    context.commit(
        torch.tensor([2, 1], dtype=torch.int32),
        torch.tensor([7, 3], dtype=torch.int32),
        torch.tensor([0, 3, 5], dtype=torch.int32),
    )
    plan.assert_called_once()
    compact.assert_called_once()
    assert len(commit.calls) == 1


def test_departure_fold_uses_staged_record_slot(monkeypatch):
    monkeypatch.setattr(recoverssm, "HAS_TILELANG", True)
    context = recoverssm.KDARecoverSSMCommitContext.create([make_layer()], spec_query_len=4, max_num_reqs=4)
    plan, compact = Mock(), Mock()
    commit = RecordingKernel()
    monkeypatch.setattr(recoverssm, "prepare_commit_plan", plan)
    monkeypatch.setattr(recoverssm, "compact_conv_state", compact)
    monkeypatch.setattr(recoverssm, "_commit_kda_state_kernel", commit)
    # A deferred step on request 0 wrote 2 accepted tokens to record slot 1
    # (the request had moved to batch row 1), owning checkpoint 7.
    replay = context.deferred_replay
    replay.rows[1] = 1
    replay.lens[1] = 2
    replay.pending[1] = 2
    replay.owner[1] = 7
    replay.owner_slot[7] = 1
    replay.request_states[0] = 7
    replay.staged = False

    replay.fold_departure(torch.tensor([0], dtype=torch.int32))

    assert len(commit.calls) == 1
    fold_lens = commit.calls[0][1][7]
    record_rows = commit.calls[0][2]["record_rows_ptr"]
    assert fold_lens.tolist() == [2]
    assert record_rows.tolist() == [1]
    assert replay.pending[1] == 0
    assert replay.owner[1] == recoverssm.NULL_BLOCK_ID
    assert replay.owner_slot[7] == tilelang_verify.NO_REPLAY_SLOT
    assert replay.request_states[0] == tilelang_verify.NO_PENDING_STATE
