# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang KDA RecoverSSM commit: fold accepted records into every layer.

The kernel is the TileLang counterpart of the Triton ``_commit_kda_state_kernel``
non-aligned path. Each task owns one (request, layer, head, value tile) and runs
the accepted window in reverse inside UB before the single writeback. Layers are
reached through one int64 pointer table, so a commit is one launch for the whole
model instead of one per layer.
"""

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher, make_tilelang_warmup_tensor

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

HEAD_DIM = 128
TABLE_ROWS = 8  # state ptr/stride, correction ptr/stride, key ptr/stride, decay ptr/stride.
PLAN_ROWS = 3  # Accepted lens, final pages and record rows.
MAX_WINDOW = 8
DMA_SLOTS = 2
THREADS = 128
WARMUP_ELEMENTS = 16


@dataclass(frozen=True)
class CommitKey:
    """Static layout embedded in the generated program."""

    layers: int
    heads: int
    window: int
    capacity: int
    index_stride: int
    state_inner: tuple[int, int, int]
    correction_inner: tuple[int, int, int]
    value_tile: int
    block_cap: int
    threads: int = THREADS


def _make_commit_jit() -> Any:
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.ascend.language.kernel import get_thread_binding

    @T.macro
    def fold(state_ub, correction_ub, key_ub, decay_ub, count):
        # S <- S * decay[pos] + correction[pos] outer key[pos], matching the
        # Triton commit's forward recurrence over the accepted prefix.
        state_flat = T.reshape(state_ub, (HEAD_DIM * HEAD_DIM,))
        key_flat = T.reshape(key_ub, (MAX_WINDOW * HEAD_DIM,))
        decay_flat = T.reshape(decay_ub, (MAX_WINDOW * HEAD_DIM,))
        correction_flat = T.reshape(correction_ub, (MAX_WINDOW * HEAD_DIM,))
        with T.SimtVF(threads=128):
            for pos in T.unroll(MAX_WINDOW, explicit=True):
                if pos < count:
                    for i in T.Parallel(HEAD_DIM * HEAD_DIM):
                        v = i // HEAD_DIM
                        k = i % HEAD_DIM
                        state_flat[i] = state_flat[i] * T.Cast(
                            "float32", decay_flat[pos * HEAD_DIM + k]
                        ) + correction_flat[pos * HEAD_DIM + v] * T.Cast("float32", key_flat[pos * HEAD_DIM + k])

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def kda_commit(
        ST,
        PageIds,
        P,
        batch: T.int32,
        pages: T.int32,
        *,
        key: CommitKey,
    ):
        layers, heads, window = key.layers, key.heads, key.window
        value_tile = key.value_tile
        block_cap = key.block_cap
        index_stride = key.index_stride
        capacity = key.capacity
        ss, cs = key.state_inner, key.correction_inner
        value_tiles = HEAD_DIM // value_tile
        per_layer = heads * value_tiles
        tasks = batch * layers * per_layer
        ni = T.dynamic("ni")

        ST: T.Tensor((TABLE_ROWS * layers,), "int64")  # type: ignore[no-redef]
        PageIds: T.StridedTensor((ni,), (index_stride,), "int32")  # type: ignore[no-redef]
        P: T.Tensor((PLAN_ROWS * capacity,), "int32")  # type: ignore[no-redef]
        with T.Kernel(block_cap) as block:  # noqa: SIM117 - preserve nested TileLang scopes
            with T.SimtVF(threads=key.threads):
                tid = get_thread_binding(0)
                state_ub = T.alloc_shared((DMA_SLOTS, HEAD_DIM, HEAD_DIM), "float32")
                correction_ub = T.alloc_shared((DMA_SLOTS, window, HEAD_DIM), "float32")
                key_ub = T.alloc_shared((DMA_SLOTS, window, HEAD_DIM), "bfloat16")
                decay_ub = T.alloc_shared((DMA_SLOTS, window, HEAD_DIM), "bfloat16")
                for slot in T.unroll(DMA_SLOTS):
                    T.ascend_set_flag("MTE3_MTE2", slot)
                for wave in T.serial((tasks + block_cap - 1) // block_cap):
                    task = wave * block_cap + block
                    safe_task = T.min(task, T.max(tasks - 1, 0))
                    row = safe_task // (layers * per_layer)
                    layer = (safe_task // per_layer) % layers
                    part = safe_task % per_layer
                    if task < tasks:
                        count = P[row]
                        src = T.cast(PageIds[row], "int64")
                        dst = T.cast(P[capacity + row], "int64")
                        record = T.cast(P[2 * capacity + row], "int64")
                        if count > 0 and src > 0 and src < pages and dst > 0 and dst < pages:
                            head = part
                            vbase = 0
                            state = T.make_tensor_from_addr(
                                ST[layer],
                                (pages, heads, HEAD_DIM, HEAD_DIM),
                                "float32",
                                strides=(ST[layers + layer], ss[0], ss[1], ss[2]),
                            )
                            correction = T.make_tensor_from_addr(
                                ST[2 * layers + layer],
                                (capacity, heads, window, HEAD_DIM),
                                "float32",
                                strides=(ST[3 * layers + layer], cs[0], cs[1], cs[2]),
                            )
                            normalized_keys = T.make_tensor_from_addr(
                                ST[4 * layers + layer],
                                (capacity, heads, window, HEAD_DIM),
                                "bfloat16",
                                strides=(ST[5 * layers + layer], window * HEAD_DIM, HEAD_DIM, 1),
                            )
                            decays = T.make_tensor_from_addr(
                                ST[6 * layers + layer],
                                (capacity, heads, window, HEAD_DIM),
                                "bfloat16",
                                strides=(ST[7 * layers + layer], window * HEAD_DIM, HEAD_DIM, 1),
                            )
                            slot = task % DMA_SLOTS
                            T.ascend_wait_flag("MTE3_MTE2", slot)
                            T.copy(state[src, head, 0:HEAD_DIM, 0:HEAD_DIM], state_ub[slot, :, :])
                            T.copy(
                                correction[record, head, 0:count, 0:HEAD_DIM],
                                correction_ub[slot, 0:count, 0:HEAD_DIM],
                            )
                            T.copy(normalized_keys[record, head, 0:count, 0:HEAD_DIM], key_ub[slot, 0:count, 0:HEAD_DIM])
                            T.copy(decays[record, head, 0:count, 0:HEAD_DIM], decay_ub[slot, 0:count, 0:HEAD_DIM])
                            T.ascend_set_flag("MTE2_V", slot)
                            T.ascend_wait_flag("MTE2_V", slot)
                            fold(
                                state_ub[slot, :, :],
                                correction_ub[slot, :, :],
                                key_ub[slot, :, :],
                                decay_ub[slot, :, :],
                                count,
                            )
                            T.ascend_set_flag("V_MTE3", slot)
                            T.ascend_wait_flag("V_MTE3", slot)
                            T.copy(state_ub[slot, :, :], state[dst, head, 0:HEAD_DIM, 0:HEAD_DIM])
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
        return {
            "compile_key": compile_key,
            "state_table": make_tilelang_warmup_tensor(torch.int64, TABLE_ROWS * compile_key.layers),
            "page_ids": make_tilelang_warmup_tensor(torch.int32, WARMUP_ELEMENTS),
            "plan": make_tilelang_warmup_tensor(torch.int32, PLAN_ROWS * compile_key.capacity),
            "batch": 1,
            "pages": 2,
        }

    @kernel_launcher
    def __call__(
        self,
        compile_key: CommitKey,
        state_table: Any,
        page_ids: Any,
        plan: Any,
        batch: int,
        pages: int,
    ) -> tuple[tuple[()], tuple[Any, ...], dict[str, Any]]:
        return (), (state_table, page_ids, plan, batch, pages), {"key": compile_key}


def _layout_key(
    checkpoint: torch.Tensor,
    correction: torch.Tensor,
    record_capacity: int,
    spec_query_len: int,
    index_stride: int,
    block_cap: int,
    *,
    layers: int,
    heads: int,
) -> CommitKey:
    state_inner = (checkpoint.stride(1), checkpoint.stride(2), checkpoint.stride(3))
    correction_inner = (correction.stride(1), correction.stride(2), correction.stride(3))
    return CommitKey(
        layers=layers,
        heads=heads,
        window=spec_query_len,
        capacity=record_capacity,
        index_stride=index_stride,
        state_inner=state_inner,
        correction_inner=correction_inner,
        value_tile=HEAD_DIM,
        block_cap=block_cap,
    )


def launch_kda_commit(
    state_table: torch.Tensor,
    page_ids: torch.Tensor,
    plan: torch.Tensor,
    batch: int,
    pages: int,
    *,
    kernel: KDACommitJitKernel,
    compile_key: CommitKey,
    block_cap: int,
) -> None:
    kernel(compile_key, state_table, page_ids, plan, batch, pages)


__all__ = ["CommitKey", "KDACommitJitKernel", "launch_kda_commit", "_layout_key"]
