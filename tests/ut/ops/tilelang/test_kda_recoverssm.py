# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts that do not require compiling the Verify operator."""

from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest
import torch
from vllm.v1.worker import workspace

from vllm_ascend.ops.tilelang.kimi import kda_recoverssm as verify


@pytest.fixture
def case(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _device: SimpleNamespace(cube_core_num=4))
    workspace.reset_workspace_manager()
    workspace.init_workspace_manager(torch.device("cpu"))
    owner = verify.KDAParallelVerify(3, 3, 4, torch.device("cpu"))
    q, k, v = torch.empty(1, 7, 9, 128, dtype=torch.bfloat16).split(3, dim=2)
    shape = (3, 3, 4, 128)
    values = dict(
        q=q,
        k=k,
        v=v,
        raw_g=torch.empty_like(q),
        raw_beta=torch.empty(1, 7, 3, dtype=q.dtype),
        A_log=torch.zeros(3),
        dt_bias=torch.zeros(384),
        lower_bound=-5.0,
        checkpoint_state=torch.empty(5, 3, 128, 128),
        correction_cache=torch.empty(shape),
        kg_cache=torch.empty(3, 3, 4, 256, dtype=q.dtype),
        query_start_loc=torch.tensor([0, 4, 7], dtype=torch.int32),
        state_indices=torch.ones(2, 4, dtype=torch.int32)[:, 0],
        spec_query_len=4,
        out=torch.empty_like(v),
        decay_cache=torch.empty(shape, dtype=q.dtype),
        normalized_key_cache=torch.empty(shape, dtype=q.dtype),
    )
    setattr(values["correction_cache"], verify.VERIFY_OWNER_ATTRIBUTE, owner)
    yield owner, values
    workspace.reset_workspace_manager()


def test_mixed_projection_strided_beta_uses_fallback(case, monkeypatch):
    owner, values = case
    bfg = torch.empty(1, 7, owner.heads * (1 + 2 * 128), dtype=torch.bfloat16)
    values["raw_beta"] = bfg[..., : owner.heads]
    assert not values["raw_beta"].is_contiguous()
    monkeypatch.setattr(verify.VerifyKernel, "executor", Mock(side_effect=AssertionError("Must not launch")))
    fallback = create_autospec(verify._fallback_verify, return_value=values["out"])
    monkeypatch.setattr(verify, "_fallback_verify", fallback)
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    fallback.assert_called_once()


def test_staged_replay_is_sliced_to_the_batch_and_never_falls_back(case, monkeypatch):
    owner, values = case
    # The context sizes its plan for the request capacity, not this step's batch.
    replay = SimpleNamespace(
        staged=True,
        rows=torch.arange(8, dtype=torch.int32),
        lens=torch.ones(8, dtype=torch.int32),
    )
    context = SimpleNamespace(deferred_replay=replay)
    monkeypatch.setattr(verify.KDARecoverSSMCommitContext, "find_for_checkpoint", lambda _state: context)
    launch = Mock(return_value=values["out"])
    fallback = Mock(side_effect=AssertionError("A staged replay must not fall back"))
    monkeypatch.setattr(verify, "_launch_kda_recoverssm_verify", launch)
    monkeypatch.setattr(verify, "_fallback_verify", fallback)

    assert verify.kda_recoverssm_verify(**values) is values["out"]
    kwargs = launch.call_args.kwargs
    assert kwargs["record_indices"].tolist() == [0, 1]
    assert kwargs["replay_commit_lens"].tolist() == [1, 1]

    # The pending rows were never folded by the commit; dropping them silently
    # would corrupt the checkpoint, so an unusable fused verify is an error.
    launch.return_value = None
    with pytest.raises(RuntimeError, match="replay is staged"):
        verify.kda_recoverssm_verify(**values)
    fallback.assert_not_called()


def test_deferred_replay_tracks_whether_a_slot_may_hold_pending():
    context = SimpleNamespace(
        commit_lens=torch.zeros(4, dtype=torch.int32),
        checkpoints=[torch.zeros(3, 1, 128, 128)],
        correction_caches=[],
    )
    replay = verify.KDADeferredReplay(context)
    states = torch.tensor([0, 1], dtype=torch.int32)

    replay.stage(2, None, states, torch.ones(2, dtype=torch.int32))
    assert not replay.pending_possible
    replay.stage(2, None, states, torch.tensor([1, 0], dtype=torch.int32))
    assert replay.pending_possible
    # Deferring every row keeps the flag on.
    replay.stage(2, None, states, None)
    assert replay.pending_possible
