# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang KDA RecoverSSM commit: fold accepted records into one layer.

The TileLang counterpart of the Triton ``_commit_kda_state_kernel``
non-aligned path, launched once per layer like the verify kernel: tensors
are passed directly (no pointer tables), each block owns one
(request, head) task, and the accepted window is folded in UB before the
single writeback.
"""

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher, make_tilelang_warmup_tensor

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

HEAD_DIM = 128
PLAN_ROWS = 3  # Accepted lens, final pages and record rows.
DMA_SLOTS = 2
THREADS = 128
WARMUP_ELEMENTS = 16


@dataclass(frozen=True)
class CommitKey:
    """Static layout embedded in the generated program."""

    heads: int
    window: int
    capacity: int
    index_stride: int
    block_cap: int
    threads: int = THREADS


def _make_commit_jit() -> Any:
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def kda_commit(
        S,
        C,
        K,
        D,
        PageIds,
        P,
        row_stride: T.int32,
        batch: T.int32,
        pages: T.int32,
        *,
        key: CommitKey,
    ):
        heads, window = key.heads, key.window
        block_cap, capacity = key.block_cap, key.capacity
        index_stride = key.index_stride
        ni = T.dynamic("ni")
        rows = T.dynamic("state_rows")
        S: T.Tensor((rows, HEAD_DIM), "float32")  # type: ignore[no-redef]
        C: T.Tensor((capacity, heads, window, HEAD_DIM), "float32")  # type: ignore[no-redef]
        K: T.Tensor((capacity, heads, window, HEAD_DIM), "bfloat16")  # type: ignore[no-redef]
        D: T.Tensor((capacity, heads, window, HEAD_DIM), "bfloat16")  # type: ignore[no-redef]
        PageIds: T.StridedTensor((ni,), (index_stride,), "int32")  # type: ignore[no-redef]
        P: T.Tensor((PLAN_ROWS, capacity), "int32")  # type: ignore[no-redef]
        tasks = batch * heads
        with T.Kernel(block_cap) as block:  # noqa: SIM117 - preserve nested TileLang scopes
            state_ub = T.alloc_shared((DMA_SLOTS, HEAD_DIM, HEAD_DIM), "float32")
            correction_ub = T.alloc_shared((DMA_SLOTS, window, HEAD_DIM), "float32")
            key_ub = T.alloc_shared((DMA_SLOTS, window, HEAD_DIM), "bfloat16")
            decay_ub = T.alloc_shared((DMA_SLOTS, window, HEAD_DIM), "bfloat16")
            for slot in T.unroll(DMA_SLOTS):
                T.ascend_set_flag("MTE3_MTE2", slot)
            for wave in T.serial((tasks + block_cap - 1) // block_cap):
                task = wave * block_cap + block
                safe_task = T.min(task, T.max(tasks - 1, 0))
                row = safe_task // heads
                head = safe_task % heads
                if task < tasks:
                    count = P[0, row]
                    src = PageIds[row]
                    dst = P[1, row]
                    record = P[2, row]
                    if (
                        count > 0
                        and count <= window
                        and record >= 0
                        and record < capacity
                        and src > 0
                        and src < pages
                        and dst > 0
                        and dst < pages
                    ):
                        # Flags pair within one physical AIV, so each block
                        # drives its own slot; a task-indexed slot would make
                        # two blocks wait on each other's notify and deadlock.
                        slot = block % DMA_SLOTS
                        state_row = src * row_stride + head * HEAD_DIM
                        T.ascend_wait_flag("MTE3_MTE2", slot)
                        T.copy(S[state_row : state_row + HEAD_DIM, 0:HEAD_DIM], state_ub[slot, :, :])
                        T.copy(C[record, head, 0:count, 0:HEAD_DIM], correction_ub[slot, 0:count, 0:HEAD_DIM])
                        T.copy(K[record, head, 0:count, 0:HEAD_DIM], key_ub[slot, 0:count, 0:HEAD_DIM])
                        T.copy(D[record, head, 0:count, 0:HEAD_DIM], decay_ub[slot, 0:count, 0:HEAD_DIM])
                        T.ascend_set_flag("MTE2_V", slot)
                        T.ascend_wait_flag("MTE2_V", slot)
                        # S <- S * decay[pos] + correction[pos] outer key[pos],
                        # the Triton commit's forward recurrence over the
                        # accepted prefix. The T.Parallel fold needs its own
                        # SimtVF region, while the sync flags and DMA copies
                        # must stay outside it: a simt_vf function can only
                        # call simt_callee functions on Ascend.
                        for pos in T.serial(window):
                            if pos < count:
                                with T.SimtVF(threads=key.threads):
                                    for i in T.Parallel(HEAD_DIM * HEAD_DIM):
                                        v = i // HEAD_DIM
                                        k = i % HEAD_DIM
                                        state_ub[slot, v, k] = state_ub[slot, v, k] * T.Cast(
                                            "float32", decay_ub[slot, pos, k]
                                        ) + correction_ub[slot, pos, v] * T.Cast(
                                            "float32", key_ub[slot, pos, k]
                                        )
                        T.ascend_set_flag("V_MTE3", slot)
                        T.ascend_wait_flag("V_MTE3", slot)
                        dst_row = dst * row_stride + head * HEAD_DIM
                        T.copy(state_ub[slot, :, :], S[dst_row : dst_row + HEAD_DIM, 0:HEAD_DIM])
                        T.ascend_set_flag("MTE3_MTE2", slot)
            for slot in T.unroll(DMA_SLOTS):
                T.ascend_wait_flag("MTE3_MTE2", slot)

    return kda_commit


class KDACommitJitKernel(AscendTileLangJitKernel[CommitKey]):
    """One commit executor per worker device and static layout."""

    def __init__(self) -> None:
        super().__init__()
        self._jit: Any = None

    def kernel(self, compile_key: CommitKey | None = None):
        if self._jit is None:
            self._jit = _make_commit_jit()
        return self._jit

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key: CommitKey) -> dict[str, Any]:
        records = compile_key.capacity * compile_key.heads * compile_key.window * HEAD_DIM
        return {
            "compile_key": compile_key,
            "state": make_tilelang_warmup_tensor(torch.float32, WARMUP_ELEMENTS * HEAD_DIM),
            "row_stride": HEAD_DIM,
            "correction": make_tilelang_warmup_tensor(torch.float32, records),
            "normalized_key": make_tilelang_warmup_tensor(torch.bfloat16, records),
            "decay": make_tilelang_warmup_tensor(torch.bfloat16, records),
            "page_ids": make_tilelang_warmup_tensor(torch.int32, WARMUP_ELEMENTS),
            "plan": make_tilelang_warmup_tensor(torch.int32, PLAN_ROWS, compile_key.capacity),
            "batch": 1,
            "pages": 2,
        }

    @kernel_launcher
    def __call__(
        self,
        compile_key: CommitKey,
        state: Any,
        row_stride: int,
        correction: Any,
        normalized_key: Any,
        decay: Any,
        page_ids: Any,
        plan: Any,
        batch: int,
        pages: int,
    ) -> tuple[tuple[()], tuple[Any, ...], dict[str, Any]]:
        return (
            (),
            (state, correction, normalized_key, decay, page_ids, plan, row_stride, batch, pages),
            {"key": compile_key},
        )


def _layout_key(
    record_capacity: int,
    spec_query_len: int,
    index_stride: int,
    block_cap: int,
    *,
    heads: int,
) -> CommitKey:
    return CommitKey(
        heads=heads,
        window=spec_query_len,
        capacity=record_capacity,
        index_stride=index_stride,
        block_cap=block_cap,
    )


__all__ = ["CommitKey", "KDACommitJitKernel", "_layout_key"]
