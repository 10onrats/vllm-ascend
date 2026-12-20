# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi TileLang RecoverSSM Verify, including its public ABI and Cube/Vector
kernel, the deferred-replay plan it folds in place (``KDADeferredReplay``),
and the TileLang commit that folds eager (non-replayed) rows."""

# Evaluate PrimFunc annotations in factory scope so dynamic buffer extents
# remain available to TileLang; postponed annotations lose those local names.

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any

import torch
from vllm.logger import logger
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher, make_tilelang_warmup_tensor
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel
from vllm_ascend.ops.triton.kda.recoverssm import KDARecoverSSMCommitContext
from vllm_ascend.ops.triton.kda.recoverssm import kda_recoverssm_verify as _fallback_verify
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

BETA_ALIGNMENT = 16  # BF16 MTE rows start on a 32-byte UB boundary.
HEAD_DIM = 128
PROBE_ROWS = 16  # A Cube projection tile holds both Q and K probes for up to eight tokens.
SIMT_THREADS = 64
# The checkpoint streams GM->UB->GM in FOLD_ROWS-row windows. Four windows
# cover a task, and two task slots (four buffers) rotate so a load only waits
# for the writeback of the task two iterations back. A task folds its windows
# in two rounds, so the second round reuses the buffers the first released.
FOLD_ROWS = HEAD_DIM // 4
FOLD_BUFFERS = 4

VERIFY_SLOTS = 2
VERIFY_SUBCORES = 2
VERIFY_QKV_PROJECTIONS = 3
MAX_VERIFY_HEADS = 128  # Bound the beta staging buffers for the model-specific fast path.
# The verify window is the speculative query length, so it covers draft
# lengths 0..MAX_VERIFY_WINDOW - 1. The fused kernel's UB staging grows with
# it; the commit gate below must stay in sync with what actually compiles.
# Windows up to eight fill one 16-row Cube probe tile (both Q and K probes);
# window nine doubles the tile to 32 rows and pads the Gram/Solve tables (see
# _probe_rows and _gram_strides). A larger window would need its UB budget
# and solve register pressure re-validated before the gate admits it.
MAX_VERIFY_WINDOW = 9
MAX_INDEX = torch.iinfo(torch.int32).max
VERIFY_OWNER_ATTRIBUTE = "_ascend_tilelang_kda_verify"
# The reverse map stores record slots, where 0 is valid. NULL_BLOCK_ID
# cannot be its empty marker: upstream defines it as 0 for the state caches.
NO_REPLAY_SLOT = -1


def _probe_rows(window_size: int) -> int:
    """Cube GEMM M tile: the 2 * window live probe rows padded to a 16-row multiple."""
    return 16 if 2 * window_size <= PROBE_ROWS else 2 * PROBE_ROWS


def _gram_strides(window_size: int) -> tuple[int, int]:
    """Row pitch of the two half-Gram pair tables and of the two diagonal tables.

    Both tables hold one copy per HEAD_DIM half, and the solve adds the two
    copies elementwise, so the pitch only has to fit the window's entries.
    """
    pairs = window_size * (window_size - 1) // 2
    return max(32, (pairs + 7) // 8 * 8), max(8, (window_size + 7) // 8 * 8)


@dataclass(frozen=True)
class VerifyLayout:
    """Code-generation layout; checkpoint capacity is a runtime extent."""

    device: torch.device
    heads: int
    window: int
    state_row_stride: int
    cube_cores: int
    record_capacity: int


@dataclass(frozen=True)
class VerifyCompileKey:
    """Only modes and strides that change the generated program belong here."""

    batch: int
    packed: bool
    index_stride: int
    gate_stride: int
    bounded: bool
    replay: bool = False


class VerifyKernel(AscendTileLangJitKernel[VerifyCompileKey]):
    """Immutable compiled executors shared only within one NPU worker/layout."""

    def __init__(self, layout: VerifyLayout):
        super().__init__()
        self.layout = layout

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key):
        # PrimFunc compilation needs descriptors only, with no device allocation.
        return {}

    def compile(self, key: VerifyCompileKey) -> None:
        if key in self._compiled_cache:
            return
        import tilelang

        layout = self.layout
        with torch.npu.device(layout.device):
            self._check_device()
            primitive = _make_kda_verify_kernel(
                batch_size=key.batch,
                window_size=layout.window,
                num_heads=layout.heads,
                state_row_stride=layout.state_row_stride,
                use_lower_bound=key.bounded,
                num_cube_cores=layout.cube_cores,
                packed_qkv=key.packed,
                index_stride=key.index_stride,
                gate_token_stride=key.gate_stride,
                use_replay=key.replay,
                record_capacity=layout.record_capacity,
            )
            self._compiled_cache[key] = tilelang.compile(
                primitive,
                target="ascend",
                execution_backend="tvm_ffi",
                pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
            )

    def executor(self, key: VerifyCompileKey):
        # This explicit PrimFunc path bypasses the base launch() method;
        # cached executors still belong to exactly one worker device.
        self._check_device()
        # A missing specialization must never compile while ACL is capturing.
        if key not in self._compiled_cache and torch.npu.is_current_stream_capturing():
            return None
        return self._get_or_compile(key)


class KDAParallelVerify:
    """Use worker scratch for ordered Verify launches in one execution slot.

    Probes and projections are temporary within a kernel, unlike the per-layer
    records read by Commit. WorkspaceManager separates ubatches and lanes;
    layers on the model execution stream can reuse its two scratch views.
    Fetch the persistent resource for every launch to select the current slot.
    Its storage is independent of other operators' growable worker scratch.
    """

    def __init__(self, capacity: int, heads: int, window: int, device: torch.device):
        self.capacity, self.heads, self.window = capacity, heads, window
        self.device = device
        self.cube_cores = int(torch.npu.get_device_properties(self.device).cube_core_num)
        self.kernel: VerifyKernel | None = None
        # Reserve the full worker bound before memory profiling/graph capture.
        # All head counts and request capacities can share this allocation.
        self._workspace()
        self._output_buffer()
        self._replay_placeholder()

    def _output_buffer(self) -> torch.Tensor:
        return current_workspace_manager().get_persistent_resource(
            ("ascend_kda_verify_output", self.device, self.capacity, self.heads, self.window),
            lambda: torch.empty(
                (1, self.capacity * self.window, self.heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device
            ),
        )

    def output(self, value: torch.Tensor) -> torch.Tensor | None:
        """Borrow output storage until the next Verify in this execution slot.

        Kimi consumes the result on the model stream before the next layer.
        Workspace lanes and ubatches retain separate addresses for replay.
        """
        if (
            value.ndim != 4
            or value.shape[0] != 1
            or value.shape[2:] != (self.heads, HEAD_DIM)
            or not 0 < value.shape[1] <= self.capacity * self.window
            or value.device != self.device
            or value.dtype != torch.bfloat16
        ):
            return None
        return self._output_buffer()[:, : value.shape[1]]

    def _workspace(self) -> tuple[torch.Tensor, torch.Tensor]:
        # The kernel ABI fixes the tile's row count, so a window that doubles
        # the probe tile gets its own persistent workspace.
        rows = _probe_rows(self.window)
        shape = (self.cube_cores * VERIFY_SUBCORES, VERIFY_SLOTS, rows, HEAD_DIM)

        def allocate():
            probes = torch.empty(shape, dtype=torch.float32, device=self.device)
            return probes, torch.empty_like(probes)

        return current_workspace_manager().get_persistent_resource(
            ("ascend_kda_verify", self.device, self.cube_cores, rows), allocate
        )

    def _replay_placeholder(self) -> torch.Tensor:
        """Stride-1 dummy for the ABI-declared replay pointers when unused."""
        return current_workspace_manager().get_persistent_resource(
            ("ascend_kda_verify_replay_placeholder", self.device, self.capacity),
            lambda: torch.zeros(self.capacity, dtype=torch.int32, device=self.device),
        )

    def layout(self, state: torch.Tensor) -> VerifyLayout | None:
        if (
            state.device != self.device
            or state.dtype != torch.float32
            or state.ndim != 4
            or state.shape[0] == 0
            or state.shape[1:] != (self.heads, HEAD_DIM, HEAD_DIM)
            or state.stride()[1:] != (HEAD_DIM * HEAD_DIM, HEAD_DIM, 1)
            or state.stride(0) < self.heads * HEAD_DIM * HEAD_DIM
            or state.stride(0) % HEAD_DIM
        ):
            return None
        rows = (state.shape[0] - 1) * state.stride(0) // HEAD_DIM + self.heads * HEAD_DIM
        # The reference's scalar row arithmetic uses signed 32-bit indices.
        if rows > MAX_INDEX:
            return None
        return VerifyLayout(
            self.device,
            self.heads,
            self.window,
            state.stride(0) // HEAD_DIM,
            self.cube_cores,
            self.capacity,
        )

    def bind(self, state: torch.Tensor, kernels: dict[VerifyLayout, VerifyKernel]) -> None:
        layout = self.layout(state)
        if layout is None:
            self.kernel = None
            return
        if layout not in kernels:
            kernels[layout] = VerifyKernel(layout)
        self.kernel = kernels[layout]

    def register_warmup(self, bounded: bool) -> None:
        if self.kernel is None:
            return
        # Kimi conv1d produces packed QKV; staged state rows have one column.
        # The window-strided view also covers eager/spec metadata variants.
        self.kernel.register_warmup(
            tuple(
                VerifyCompileKey(batch, True, stride, self.heads * HEAD_DIM, bounded, replay)
                for batch in range(1, self.capacity + 1)
                for stride in (1, self.window)
                for replay in (False, True)
            )
        )

    def register_warmup_keys(self, keys) -> None:
        """Register just the keys a benchmark will actually launch."""
        if self.kernel is not None and keys:
            self.kernel.register_warmup(tuple(dict.fromkeys(keys)))

    def __call__(
        self,
        q,
        k,
        v,
        raw_g,
        beta,
        a_log,
        bias,
        lower_bound,
        state,
        correction,
        kg,
        starts,
        indices,
        out,
        decay,
        normalized_key,
        record_indices=None,
        replay_commit_lens=None,
    ):
        layout = self.layout(state)
        if layout is None or not self._eligible(
            q, k, v, raw_g, beta, a_log, bias, correction, kg, starts, indices, out, decay, normalized_key
        ):
            return None
        kernel = self.kernel
        if kernel is None or kernel.layout != layout:
            if torch.npu.is_current_stream_capturing():
                return None
            self.kernel = kernel = VerifyKernel(layout)
        batch, tokens = indices.shape[0], q.shape[1]
        packed = q.stride(1) == VERIFY_QKV_PROJECTIONS * self.heads * HEAD_DIM
        replay = record_indices is not None and replay_commit_lens is not None
        if replay and (
            record_indices.shape != (batch,)
            or replay_commit_lens.shape != (batch,)
            or record_indices.dtype != torch.int32
            or replay_commit_lens.dtype != torch.int32
            or record_indices.device != self.device
            or replay_commit_lens.device != self.device
        ):
            return None
        key = VerifyCompileKey(batch, packed, indices.stride(0), raw_g.stride(1), lower_bound is not None, replay)
        executor = kernel.executor(key)
        if executor is None:
            return None
        if packed:
            q = q.as_strided(
                (1, tokens, VERIFY_QKV_PROJECTIONS * self.heads, HEAD_DIM),
                (
                    tokens * VERIFY_QKV_PROJECTIONS * self.heads * HEAD_DIM,
                    VERIFY_QKV_PROJECTIONS * self.heads * HEAD_DIM,
                    HEAD_DIM,
                    1,
                ),
            )
            k = v = q
        total_rows = (state.shape[0] - 1) * layout.state_row_stride + self.heads * HEAD_DIM
        state_flat = state.as_strided((total_rows, HEAD_DIM), (HEAD_DIM, 1))
        cores = min(self.cube_cores, (batch * self.heads + 1) // VERIFY_SUBCORES)
        probes, projected = self._workspace()
        executor(
            q,
            k,
            v,
            raw_g,
            beta,
            a_log,
            bias.view(self.heads, HEAD_DIM),
            state_flat,
            correction,
            kg,
            out,
            decay,
            normalized_key,
            starts,
            indices,
            probes[: cores * VERIFY_SUBCORES],
            projected[: cores * VERIFY_SUBCORES],
            (record_indices[:batch] if replay else self._replay_placeholder()[:batch]),
            (replay_commit_lens[:batch] if replay else self._replay_placeholder()[:batch]),
            lower_bound or 0.0,
            NULL_BLOCK_ID,
        )
        return out

    def _eligible(self, q, k, v, raw_g, beta, a_log, bias, correction, kg, starts, indices, out, decay, normalized_key):
        # Keep layout checks needed for safe kernel addressing and fallback.
        if q.ndim != 4 or q.shape[0] != 1 or indices.ndim != 1 or starts.ndim != 1:
            return False
        batch, heads, window = indices.shape[0], self.heads, self.window
        if (
            not 0 < batch <= self.capacity
            or heads != q.shape[2]
            or q.shape[-1] != HEAD_DIM
            or k.shape != q.shape
            or v.shape != q.shape
            or raw_g.shape != q.shape
            or beta.shape != (1, q.shape[1], heads)
            or starts.shape[0] != batch + 1
            or not 0 < q.shape[1] <= batch * window
            or a_log.shape != (heads,)
            or bias.numel() != heads * HEAD_DIM
            or correction.shape != (self.capacity, heads, window, HEAD_DIM)
            or kg.shape != (self.capacity, heads, window, 2 * HEAD_DIM)
            or out.shape != v.shape
        ):
            return False
        tensors = (q, k, v, raw_g, beta, kg, out, decay, normalized_key)
        if any(t is None or t.device != self.device or t.dtype != torch.bfloat16 for t in tensors):
            return False
        if any(t.device != self.device or t.dtype != torch.float32 for t in (a_log, bias, correction)):
            return False
        if starts.device != self.device or indices.device != self.device:
            return False
        if any(t.stride()[2:] != (HEAD_DIM, 1) for t in (q, k, v, raw_g)):
            return False
        if starts.dtype != torch.int32 or starts.stride(0) != 1 or indices.dtype != torch.int32:
            return False
        if not all(t.is_contiguous() for t in (beta, a_log, bias, correction, kg, out, decay, normalized_key)):
            return False
        if decay.shape != correction.shape or normalized_key.shape != correction.shape:
            return False
        token_stride = heads * HEAD_DIM
        if q.stride(1) == token_stride:
            return k.stride(1) == v.stride(1) == token_stride
        if (
            q.stride(1) != VERIFY_QKV_PROJECTIONS * token_stride
            or k.stride(1) != q.stride(1)
            or v.stride(1) != q.stride(1)
        ):
            return False
        storage = q.untyped_storage().data_ptr()
        return (
            k.untyped_storage().data_ptr() == storage == v.untyped_storage().data_ptr()
            and k.data_ptr() - q.data_ptr() == token_stride * q.element_size()
            and v.data_ptr() - q.data_ptr() == 2 * token_stride * q.element_size()
        )


def _launch_kda_recoverssm_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,
    correction_cache: torch.Tensor,
    kg_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    out: torch.Tensor,
    decay_cache: torch.Tensor | None = None,
    normalized_key_cache: torch.Tensor | None = None,
    record_indices: torch.Tensor | None = None,
    replay_commit_lens: torch.Tensor | None = None,
    *,
    owner: KDAParallelVerify,
) -> torch.Tensor | None:
    """Launch TileLang Verify, or return None for the Kimi caller to fall back.

    Unsupported inputs and capture-time specialization misses leave the
    checkpoint and per-layer records untouched. Scratch belongs to the worker.
    """
    if owner.window != spec_query_len:
        return None
    return owner(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        lower_bound,
        checkpoint_state,
        correction_cache,
        kg_cache,
        query_start_loc,
        state_indices,
        out,
        decay_cache,
        normalized_key_cache,
        record_indices,
        replay_commit_lens,
    )


def prepare_kda_verify(layers: Sequence[object]) -> None:
    """Reserve scratch/output for selected KDA layers before memory profiling.

    The correction tensor owns the prepared object for its lifetime. Runtime
    only reads this private attribute; tensor values and layout are unchanged.
    """
    if not (HAS_TILELANG and is_950() and find_spec("tilelang.ascend") is not None):
        return
    for layer in layers:
        records = getattr(layer, "recoverssm_records", None)
        if records is None:
            continue
        correction = records.correction
        capacity, heads, window, dim = correction.shape
        if (
            correction.dtype != torch.float32
            or records.key_gate.dtype != torch.bfloat16
            or dim != HEAD_DIM
            or not 0 < heads <= MAX_VERIFY_HEADS
            or not 2 <= window <= MAX_VERIFY_WINDOW
        ):
            continue
        if getattr(correction, VERIFY_OWNER_ATTRIBUTE, None) is None:
            setattr(correction, VERIFY_OWNER_ATTRIBUTE, KDAParallelVerify(capacity, heads, window, correction.device))


def register_kda_verify(layers: Mapping[str, Any], *, warmup: bool = True, keys=None) -> None:
    """Bind final KV layouts and register keys in the worker's active window."""
    kernels: dict[VerifyLayout, VerifyKernel] = {}
    for layer in layers.values():
        correction = getattr(getattr(layer, "recoverssm_records", None), "correction", None)
        owner = getattr(correction, VERIFY_OWNER_ATTRIBUTE, None)
        if owner is None:
            continue
        cache = getattr(layer, "kv_cache", None)
        if not isinstance(cache, (tuple, list)) or len(cache) != 2:
            raise RuntimeError("TileLang KDA Verify requires KV binding before registration.")
        owner.bind(cache[1], kernels)
        if owner.kernel is None:
            logger.warning_once("TileLang KDA Verify checkpoint layout is unsupported; using the existing verifier.")
        elif keys is not None:
            owner.register_warmup_keys(keys)
        elif warmup:
            owner.register_warmup(layer.gate_lower_bound is not None)
    if warmup and keys is None:
        _register_commit_warmup(layers)


class KDADeferredReplay:
    """The deferred RecoverSSM plan the fused verify folds in place.

    A staged step routes each row's records to the record slot that owns
    its pending count and leaves its accepted tokens for the next verify,
    which folds them while it loads the checkpoint anyway. Only the fused
    verify honors the plan, so a step stages it only while ``ready`` holds;
    the commit context applies it through ``stage``/``gate_commit``.

    A request that leaves before its next verify takes its pending count
    with it: nothing reads that checkpoint afterwards. A finished request's
    state is freed, a preempted one is rebuilt by its prefill, which also
    clears the slot's accounting, and a cached prefix block was written by
    an eager row. vLLM's deferred RecoverSSM relies on the same property.
    """

    def __init__(self, context: KDARecoverSSMCommitContext):
        self.context = context
        max_num_reqs = context.commit_lens.shape[0]
        device = context.commit_lens.device
        self.pending = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        # The owner check drops counts a departed request left on a reused slot.
        self.owner = torch.full((max_num_reqs,), NULL_BLOCK_ID, dtype=torch.int32, device=device)
        # Keyed by checkpoint slot, whose range is the mamba page count: the
        # record slot that holds the pending count, so a request that changes
        # batch row still finds it.
        self.owner_slot = torch.full(
            (context.checkpoints[0].shape[0],), NO_REPLAY_SLOT, dtype=torch.int32, device=device
        )
        self.rows = torch.arange(max_num_reqs, dtype=torch.int32, device=device)
        self.lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.eager = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.row_ids = torch.arange(max_num_reqs, dtype=torch.int32, device=device)
        # True while this step's builder staged a plan the commit did not consume.
        self.staged = False

    @property
    def ready(self) -> bool:
        """Whether every bound layer's fused verify can fold a staged plan.

        Only that kernel routes records to the staged rows and folds the
        pending lens. A model or layout without it must run the stock
        pipeline unstaged, so the metadata builder skips ``stage``.
        """
        if not (HAS_TILELANG and is_950()):
            return False
        return all(
            getattr(getattr(correction, VERIFY_OWNER_ATTRIBUTE, None), "kernel", None) is not None
            for correction in self.context.correction_caches
        )

    def stage(
        self,
        num_spec_decodes: int,
        request_indices: torch.Tensor | None,
        state_indices: torch.Tensor,
        eager: torch.Tensor | None,
    ) -> None:
        """Stage the record slots and lens the next verify reads.

        Args:
            num_spec_decodes: this step's speculative rows.
            request_indices: each spec row's request index, used as its record
                slot when it has no pending replay; None on pure speculative
                steps (batch rows are the slots).
            state_indices: each spec row's checkpoint slot; a pending count
                only replays while the same slot still owns it.
            eager: per row (1: fold now, e.g. near a mamba block boundary;
                0: may defer), or None.
        """
        if request_indices is None:
            request_indices = self.row_ids
        self.rows.fill_(-1)
        self.lens.zero_()
        if num_spec_decodes > 0:
            states = state_indices[:num_spec_decodes].to(torch.int64)
            # The pending count lives on the record slot that wrote it. A
            # request that moved to another batch row still owns the same
            # checkpoint slot, so the reverse map finds that record slot
            # wherever the row sits now.
            slots = self.owner_slot[states].to(torch.int64)
            valid = slots != NO_REPLAY_SLOT
            safe_slots = slots.clamp(min=0)
            owner_ok = valid & (self.owner[safe_slots].to(torch.int64) == states)
            # Rows without a pending replay keep writing records to their own
            # slot; -1 would address the record buffers out of bounds.
            fallback = request_indices[:num_spec_decodes].to(torch.int64)
            self.rows[:num_spec_decodes] = torch.where(owner_ok, safe_slots, fallback).to(torch.int32)
            self.lens[:num_spec_decodes] = torch.where(
                owner_ok, self.pending[safe_slots], torch.zeros_like(self.lens[:num_spec_decodes])
            )
            # Consumed by this step's verify, so no later commit folds them twice.
            self.pending[safe_slots[owner_ok]] = 0
            self.owner_slot[states] = NO_REPLAY_SLOT
        self.eager.zero_()
        if eager is not None:
            self.eager[:num_spec_decodes].copy_(eager, non_blocking=True)
        self.staged = True

    def clear_request_slots(self, state_indices: torch.Tensor) -> None:
        """Reset the accounting of checkpoints that prefill again (a
        newcomer, resume or recompute): the departed owner's pending count
        must never fold into the fresh state's first verify.

        Keyed by checkpoint slot, because a rebuilt state keeps its slot
        while the request that owned the pending count may be gone.
        """
        states = state_indices.to(torch.int64).clamp(min=0)
        record_slots = self.owner_slot[states].to(torch.int64)
        valid = record_slots != NO_REPLAY_SLOT
        safe_slots = record_slots.clamp(min=0)
        self.pending[safe_slots[valid]] = 0
        self.owner[safe_slots[valid]] = NULL_BLOCK_ID
        self.owner_slot[states] = NO_REPLAY_SLOT

    def gate_commit(
        self,
        batch: int,
        state_indices: torch.Tensor,
        align_mode: bool,
    ) -> None:
        """Book the step's accepted tokens as pending and mask the deferred
        rows' fold (after the convolution consumed the ungated lens).

        A deferred→eager flip needs no special case: the next verify still
        folds the pending lens, then its commit folds its own.
        """
        context = self.context
        # Eager rows (near a mamba block boundary) keep the commit path: the
        # fused replay's in-place writes miss the boundary snapshots.
        deferred = self.eager[:batch] == 0
        # The verify wrote this step's records to the staged rows, so the
        # pending count is keyed by that row: a request that replays an older
        # record slot keeps writing there, not to its own request slot.
        slots = self.rows[:batch].to(torch.int64)
        states = state_indices[:batch].to(torch.int64)
        self.pending[slots] = torch.where(
            deferred, context.commit_lens[:batch], torch.zeros_like(context.commit_lens[:batch])
        )
        self.owner[slots] = state_indices[:batch]
        self.owner_slot[states] = torch.where(
            deferred,
            slots.to(torch.int32),
            torch.full_like(slots.to(torch.int32), NO_REPLAY_SLOT),
        )
        if align_mode:
            context.state_commit_lens[:batch].masked_fill_(deferred, 0)
            context.boundary_commit_lens[:batch].masked_fill_(deferred, 0)
        else:
            context.commit_lens[:batch].masked_fill_(deferred, 0)


def launch_tilelang_commit(
    context: KDARecoverSSMCommitContext,
    batch: int,
    state_indices: torch.Tensor,
    record_rows: torch.Tensor | None,
) -> bool:
    """Fold this step's accepted tokens with the TileLang commit kernel.

    Returns False when the layout is unsupported so the caller keeps the
    Triton commit. One launch per layer, mirroring the verify kernel's
    interface: tensors are passed directly, no pointer tables.
    ``record_rows`` selects each row's record slot; None reads each row
    from its own slot.
    """
    if batch == 0 or context.spec_query_len > 8 or len(context.checkpoints) == 0:
        return False
    if not prepare_tilelang_commit(context):
        return False
    tilelang_commit = context.tilelang_commit
    kernel = tilelang_commit["kernel"]
    stride = state_indices.stride(0)
    key = _tilelang_commit_key(context, stride)
    if key.capacity < batch:
        return False
    if tilelang_commit["plan_buffer"] is None:
        # The packed ABI checks the plan's shape against the capacity
        # compiled into the key, which is the record cache's row count.
        tilelang_commit["plan_buffer"] = torch.empty(
            3, context.correction_caches[0].shape[0], dtype=torch.int32, device=state_indices.device
        )
        tilelang_commit["record_arange"] = torch.arange(
            context.correction_caches[0].shape[0], dtype=torch.int32, device=state_indices.device
        )
    plan_buffer = tilelang_commit["plan_buffer"]
    plan_buffer[0, :batch].copy_(context.commit_lens[:batch])
    plan_buffer[1, :batch].copy_(context.final_state_indices[:batch])
    if record_rows is None:
        plan_buffer[2, :batch].copy_(tilelang_commit["record_arange"][:batch])
    else:
        plan_buffer[2, :batch].copy_(record_rows[:batch])
    state_ref = context.checkpoints[0]
    pages, heads = state_ref.shape[0], state_ref.shape[1]
    row_stride = state_ref.stride(0) // 128
    rows = (pages - 1) * row_stride + heads * 128
    state_flat = state_ref.as_strided(
        (rows, 128),
        (128, 1),
    )
    page_ids = state_indices[:batch]
    for state, correction, normalized_key, decay in zip(
        context.checkpoints,
        context.correction_caches,
        context.normalized_key_caches,
        context.decay_caches,
    ):
        layer_state = (
            state_flat
            if state is state_ref
            else state.as_strided(
                ((pages - 1) * (state.stride(0) // 128) + heads * 128, 128),
                (128, 1),
            )
        )
        kernel(
            key,
            layer_state,
            row_stride,
            correction,
            normalized_key,
            decay,
            page_ids,
            plan_buffer,
            batch,
            pages,
        )
    return True


def prepare_tilelang_commit(context: KDARecoverSSMCommitContext, *, register: bool = True) -> bool:
    """Build the kernel holder on ``context.tilelang_commit`` once per context."""
    if context.tilelang_commit is None:
        checkpoint = context.checkpoints[0]
        correction = context.correction_caches[0]
        if checkpoint.dtype != torch.float32 or correction.dtype != torch.float32:
            return False
        if checkpoint.shape[2:] != (128, 128) or checkpoint.stride()[1:] != (128 * 128, 128, 1):
            return False
        if (
            not correction.is_contiguous()
            or not context.normalized_key_caches[0].is_contiguous()
            or not context.decay_caches[0].is_contiguous()
        ):
            return False
        context.tilelang_commit = {
            "kernel": KDACommitJitKernel(),
            "plan_buffer": None,
            "block_cap": min(64, get_vectorcore_num()),
            "keys": {},
        }
        if register:
            register_tilelang_commit_warmup(context)
    return True


def register_tilelang_commit_warmup(context: KDARecoverSSMCommitContext) -> None:
    """Precompile the commit keys this context can launch."""
    if context.tilelang_commit is None:
        return
    context.tilelang_commit["kernel"].register_warmup(
        tuple(_tilelang_commit_key(context, stride) for stride in dict.fromkeys((1, context.spec_query_len)))
    )


def _tilelang_commit_key(context: KDARecoverSSMCommitContext, stride: int) -> Any:
    tilelang_commit = context.tilelang_commit
    if stride not in tilelang_commit["keys"]:
        tilelang_commit["keys"][stride] = _layout_key(
            context.correction_caches[0].shape[0],
            context.spec_query_len,
            stride,
            tilelang_commit["block_cap"],
            heads=context.checkpoints[0].shape[1],
        )
    return tilelang_commit["keys"][stride]


def _register_commit_warmup(layers: Mapping[str, Any]) -> None:
    """Precompile the commit layout through the context that will launch it."""
    context = KDARecoverSSMCommitContext.find_for_layers(list(layers.values()))
    if context is None:
        return
    if not prepare_tilelang_commit(context, register=False):
        return
    register_tilelang_commit_warmup(context)


def kda_recoverssm_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,
    correction_cache: torch.Tensor,
    kg_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    *,
    out: torch.Tensor | None = None,
    decay_cache: torch.Tensor,
    normalized_key_cache: torch.Tensor,
) -> torch.Tensor:
    """Verify with the prepared worker backend or the Triton fallback.

    Worker setup attaches private Python metadata to the correction tensor;
    no addresses or process-global registry are used. Views/clones without
    this binding use the existing verifier. A default output is borrowed
    until the next Verify in this workspace execution slot. A staged replay
    never takes the fallback: only this kernel folds the pending rows and
    routes the step's records to their request slots.
    """
    arguments = (
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        lower_bound,
        checkpoint_state,
        correction_cache,
        kg_cache,
        query_start_loc,
        state_indices,
        spec_query_len,
    )
    owner = getattr(correction_cache, VERIFY_OWNER_ATTRIBUTE, None)
    context = KDARecoverSSMCommitContext.find_for_checkpoint(checkpoint_state)
    replay = context.deferred_replay if context is not None else None
    staged = replay is not None and replay.staged
    if owner is not None:
        if out is None:
            out = owner.output(v)
        if out is not None:
            # The context sizes its plan for the request capacity.
            batch = state_indices.shape[0]
            result = _launch_kda_recoverssm_verify(
                *arguments,
                out=out,
                decay_cache=decay_cache,
                normalized_key_cache=normalized_key_cache,
                record_indices=replay.rows[:batch] if staged else None,
                replay_commit_lens=replay.lens[:batch] if staged else None,
                owner=owner,
            )
            if result is not None:
                return result
    if staged:
        raise RuntimeError(
            "KDA RecoverSSM replay is staged but this layer has no usable TileLang "
            "fused verify; the Triton fallback cannot fold the pending rows."
        )
    return _fallback_verify(
        *arguments,
        out=out,
        decay_cache=decay_cache,
        normalized_key_cache=normalized_key_cache,
    )


def _make_record_pack_source(window_size: int) -> str:
    lines = [
        "{",
        "  __ubuf__ bfloat16_t* kp = (__ubuf__ bfloat16_t*)k_bf.data();",
        "  __ubuf__ bfloat16_t* kop = (__ubuf__ bfloat16_t*)k_out_bf.data();",
        "  __VEC_SCOPE__ {",
        "    auto pg16 = pset_b16(PAT_ALL);",
        "    pto::RegTensor<bfloat16_t> vk;",
    ]
    for t in range(window_size):
        lines.append(f"    vlds(vk, kp, {t * 128}, NORM);")
        lines.append(f"    vsts(vk, kop, {t * 128}, NORM_B16, pg16);")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _make_preprocess_source(window_size: int, use_lower_bound: bool) -> str:
    """Zero-V2S fused Q/K L2-norm + dt_bias + Gate + step decay d_t + cumprod expG + P_ub.
    Stores ALL d_0..d_{T-1} = exp(gate[0..T-1]) into G_ub[0..T-1] (ready for both Gram
    and optional PR #1 `decay_cache`), and normalized_k into k_hat (ready for `normalized_key_cache`).
    """
    # Normalize all tokens before Cube consumes their decayed Q/K probes.
    lines = [
        "{",
        "  __ubuf__ float* sap = (__ubuf__ float*)s_args.data();",
        "  float neg_a_val = -sap[0];",
    ]
    if use_lower_bound:
        lines.append("  float lb_val = sap[1];")
    lines.extend(
        [
            "  __ubuf__ float* qfp = (__ubuf__ float*)q_f.data();",
            "  __ubuf__ float* kfp = (__ubuf__ float*)k_f.data();",
            "  __ubuf__ float* qhp = (__ubuf__ float*)q_hat.data();",
            "  __ubuf__ float* khp = (__ubuf__ float*)k_hat.data();",
            "  __ubuf__ float* grp = (__ubuf__ float*)g_raw.data();",
            "  __ubuf__ float* dtp = (__ubuf__ float*)dt_ub.data();",
            "  __ubuf__ float* dp = (__ubuf__ float*)G_ub.data();",
            "  __ubuf__ float* Pp = (__ubuf__ float*)P_ub.data();",
            "  __VEC_SCOPE__ {",
            "    auto pg32 = pset_b32(PAT_ALL);",
            "    uint32_t one = 1;",
            "    auto pg1 = pto::CreatePredicate<float>(one);",
            "    pto::RegTensor<float> vdt0, vdt1, vexpG0, vexpG1, vone, vscale;",
            "    pto::RegTensor<float> vq0, vq1, vk0, vk1, vt0, vt1, vrq, vrk, vsq, vsk;",
            "    pto::RegTensor<float> vg0, vg1, va0, va1, vd0, vd1;",
        ]
    )
    if use_lower_bound:
        lines.append("    pto::RegTensor<float> vlb;")
        lines.append("    vdup(vlb, lb_val, pg32, MODE_ZEROING);")
    else:
        lines.append("    pto::RegTensor<float> vr0, vr1;")
    lines.extend(
        [
            "    vdup(vone, 1.0f, pg1, MODE_ZEROING);",
            "    vdup(vscale, 0.08838834764831845f, pg1, MODE_ZEROING);",
            "    vlds(vdt0, dtp, 0, NORM);",
            "    vlds(vdt1, dtp, 64, NORM);",
        ]
    )
    for t in range(window_size):
        off0 = t * 128
        off1 = off0 + 64
        pq0 = (window_size + t) * 128
        pq1 = pq0 + 64
        lines.append(f"    vlds(vq0, qfp, {off0}, NORM);")
        lines.append(f"    vlds(vq1, qfp, {off1}, NORM);")
        lines.append(f"    vlds(vk0, kfp, {off0}, NORM);")
        lines.append(f"    vlds(vk1, kfp, {off1}, NORM);")
        lines.append("    vmul(vt0, vq0, vq0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vq1, vq1, pg32, MODE_ZEROING);")
        lines.append("    vadd(vt0, vt0, vt1, pg32, MODE_ZEROING);")
        lines.append("    vcadd(vrq, vt0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt0, vk0, vk0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vk1, vk1, pg32, MODE_ZEROING);")
        lines.append("    vadd(vt0, vt0, vt1, pg32, MODE_ZEROING);")
        lines.append("    vcadd(vrk, vt0, pg32, MODE_ZEROING);")
        if t == 0:
            lines.append("    vector_bool zero_q, zero_k;")
        # The fp32 sum of squares can round below zero or land on a tiny
        # positive value; vsqrt/vdiv would then emit NaN or Inf into G_ub and
        # every downstream Gram and solve. Clamp before the zero test.
        lines.append("    vmaxs(vrq, vrq, 0.0f, pg32, MODE_ZEROING);")
        lines.append("    vmaxs(vrk, vrk, 0.0f, pg32, MODE_ZEROING);")
        lines.append("    vcmps_eq(zero_q, vrq, 0.0f, pg1);")
        lines.append("    vcmps_eq(zero_k, vrk, 0.0f, pg1);")
        lines.append("    vsel(vrq, vone, vrq, zero_q);")
        lines.append("    vsel(vrk, vone, vrk, zero_k);")
        lines.append("    vmaxs(vrq, vrq, 1e-12f, pg32, MODE_ZEROING);")
        lines.append("    vmaxs(vrk, vrk, 1e-12f, pg32, MODE_ZEROING);")
        lines.append("    vsqrt(vsq, vrq, pg1, MODE_ZEROING);")
        lines.append("    vsqrt(vsk, vrk, pg1, MODE_ZEROING);")
        lines.append("    vdiv(vrq, vscale, vsq, pg1);")
        lines.append("    vdiv(vrk, vone, vsk, pg1);")
        lines.append("    vdup(vt0, vrq, pg32, POS_LOWEST, MODE_ZEROING);")
        lines.append("    vdup(vt1, vrk, pg32, POS_LOWEST, MODE_ZEROING);")
        lines.append("    vmul(vq0, vq0, vt0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vq1, vq1, vt0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vk0, vk0, vt1, pg32, MODE_ZEROING);")
        lines.append("    vmul(vk1, vk1, vt1, pg32, MODE_ZEROING);")
        lines.append(f"    vsts(vq0, qhp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vq1, qhp, {off1}, NORM_B32, pg32);")
        lines.append(f"    vsts(vk0, khp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vk1, khp, {off1}, NORM_B32, pg32);")
        lines.append(f"    vlds(vg0, grp, {off0}, NORM);")
        lines.append(f"    vlds(vg1, grp, {off1}, NORM);")
        lines.append("    vadd(vg0, vg0, vdt0, pg32, MODE_ZEROING);")
        lines.append("    vadd(vg1, vg1, vdt1, pg32, MODE_ZEROING);")
        if use_lower_bound:
            lines.append("    vmuls(va0, vg0, neg_a_val, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va1, vg1, neg_a_val, pg32, MODE_ZEROING);")
            lines.append("    vexp(va0, va0, pg32, MODE_ZEROING);")
            lines.append("    vexp(va1, va1, pg32, MODE_ZEROING);")
            lines.append("    vadds(va0, va0, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vadds(va1, va1, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vdiv(va0, vlb, va0, pg32, MODE_ZEROING);")
            lines.append("    vdiv(va1, vlb, va1, pg32, MODE_ZEROING);")
        else:
            lines.append("    vabs(va0, vg0, pg32);")
            lines.append("    vabs(va1, vg1, pg32);")
            lines.append("    vmuls(va0, va0, -1.0f, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va1, va1, -1.0f, pg32, MODE_ZEROING);")
            lines.append("    vexp(va0, va0, pg32, MODE_ZEROING);")
            lines.append("    vexp(va1, va1, pg32, MODE_ZEROING);")
            lines.append("    vadds(va0, va0, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vadds(va1, va1, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vln(va0, va0, pg32, MODE_ZEROING);")
            lines.append("    vln(va1, va1, pg32, MODE_ZEROING);")
            lines.append("    vmaxs(vr0, vg0, 0.0f, pg32, MODE_ZEROING);")
            lines.append("    vmaxs(vr1, vg1, 0.0f, pg32, MODE_ZEROING);")
            lines.append("    vadd(va0, vr0, va0, pg32, MODE_ZEROING);")
            lines.append("    vadd(va1, vr1, va1, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va0, va0, neg_a_val, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va1, va1, neg_a_val, pg32, MODE_ZEROING);")
        lines.append("    vexp(vd0, va0, pg32, MODE_ZEROING);")
        lines.append("    vexp(vd1, va1, pg32, MODE_ZEROING);")
        # Store decay[t] = exp(gate[t]) for ALL t=0..T-1 (t=0 needed for decay_cache!)
        lines.append(f"    vsts(vd0, dp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vd1, dp, {off1}, NORM_B32, pg32);")
        if t == 0:
            lines.append("    vmuls(vexpG0, vd0, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vmuls(vexpG1, vd1, 1.0f, pg32, MODE_ZEROING);")
        else:
            lines.append("    vmul(vexpG0, vexpG0, vd0, pg32, MODE_ZEROING);")
            lines.append("    vmul(vexpG1, vexpG1, vd1, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt0, vk0, vexpG0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vk1, vexpG1, pg32, MODE_ZEROING);")
        lines.append(f"    vsts(vt0, Pp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vt1, Pp, {off1}, NORM_B32, pg32);")
        lines.append("    vmul(vt0, vq0, vexpG0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vq1, vexpG1, pg32, MODE_ZEROING);")
        lines.append(f"    vsts(vt0, Pp, {pq0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vt1, Pp, {pq1}, NORM_B32, pg32);")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _make_gram_source(window_size: int) -> str:
    """Zero-vexp register-resident intra-window Gram via backward step-decay products."""
    pair_stride, diag_stride = _gram_strides(window_size)
    lines = [
        "{",
        "  __ubuf__ float* dp = (__ubuf__ float*)G_ub.data();",
        "  __ubuf__ float* khp = (__ubuf__ float*)k_hat.data();",
        "  __ubuf__ float* qhp = (__ubuf__ float*)q_hat.data();",
        "  __ubuf__ float* akkp = (__ubuf__ float*)akk.data();",
        "  __ubuf__ float* aqkp = (__ubuf__ float*)aqk.data();",
        "  __ubuf__ float* dqp = (__ubuf__ float*)diag.data();",
    ]
    for half_idx, h_off in enumerate((0, 64)):
        pair_base = half_idx * pair_stride
        diag_base = half_idx * diag_stride
        lines.append("  __VEC_SCOPE__ {")
        lines.append("    auto pg32 = pset_b32(PAT_ALL);")
        lines.append("    uint32_t one = 1;")
        lines.append("    auto pg1 = pto::CreatePredicate<float>(one);")
        d_decls = ", ".join(f"vd{t}" for t in range(1, window_size))
        k_decls = ", ".join(f"vk{t}" for t in range(window_size))
        lines.append(f"    pto::RegTensor<float> {d_decls};")
        lines.append(f"    pto::RegTensor<float> {k_decls};")
        lines.append("    pto::RegTensor<float> vqt, vdec, vksd, vkk, vqk, vr1, vr2;")
        for t in range(1, window_size):
            lines.append(f"    vlds(vd{t}, dp, {t * 128 + h_off}, NORM);")
        for t in range(window_size):
            lines.append(f"    vlds(vk{t}, khp, {t * 128 + h_off}, NORM);")
        for t in range(window_size):
            lines.append(f"    vlds(vqt, qhp, {t * 128 + h_off}, NORM);")
            lines.append(f"    vmul(vqk, vqt, vk{t}, pg32, MODE_ZEROING);")
            lines.append("    vcadd(vr1, vqk, pg32, MODE_ZEROING);")
            lines.append(f"    vsts(vr1, dqp, {diag_base + t}, ONEPT_B32, pg1);")
            base_t = t * (t - 1) // 2
            for s in range(t - 1, -1, -1):
                idx = base_t + s
                if s == t - 1:
                    lines.append(f"    vmul(vksd, vk{s}, vd{t}, pg32, MODE_ZEROING);")
                    if t > 1:
                        lines.append(f"    vmuls(vdec, vd{t}, 1.0f, pg32, MODE_ZEROING);")
                else:
                    lines.append(f"    vmul(vdec, vdec, vd{s + 1}, pg32, MODE_ZEROING);")
                    lines.append(f"    vmul(vksd, vk{s}, vdec, pg32, MODE_ZEROING);")
                lines.append(f"    vmul(vkk, vk{t}, vksd, pg32, MODE_ZEROING);")
                lines.append("    vmul(vqk, vqt, vksd, pg32, MODE_ZEROING);")
                lines.append("    vcadd(vr1, vkk, pg32, MODE_ZEROING);")
                lines.append("    vcadd(vr2, vqk, pg32, MODE_ZEROING);")
                lines.append(f"    vsts(vr1, akkp, {pair_base + idx}, ONEPT_B32, pg1);")
                lines.append(f"    vsts(vr2, aqkp, {pair_base + idx}, ONEPT_B32, pg1);")
        lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _make_correction_solve_source(window_size: int) -> str:
    """Lower-triangular correction solve and verify output for one task.

    vc[t] = beta[t] * (v[t] - Y_k[t] + sum_{s<t} akk[t][s] * vc[s]) and
    o[t] = Y_q[t] + sum_{s<t} aqk[t][s] * vc[s] + diag[t] * vc[t], with the two
    HEAD_DIM halves of each Gram table summed on the scalar side first.
    """
    n_pairs = window_size * (window_size - 1) // 2
    pair_stride, diag_stride = _gram_strides(window_size)
    # Past eight tokens the solve gets one vector scope per token. The single
    # unrolled scope references 2 * n_pairs + 2 * window scalar table entries;
    # at window nine (90 entries) the vector core feeds the later vaxpy
    # instructions wrong scalars even though the tables in UB are correct.
    # A per-token scope references at most 2 * window entries and re-reads
    # the earlier corrections from c_ub.
    per_token_scopes = window_size > PROBE_ROWS // 2
    lines = [
        "{",
        "  __ubuf__ float* akkp = (__ubuf__ float*)akk.data();",
        "  __ubuf__ float* aqkp = (__ubuf__ float*)aqk.data();",
        "  __ubuf__ float* dqp = (__ubuf__ float*)diag.data();",
        "  __ubuf__ float* bp = (__ubuf__ float*)beta_cur.data();",
        f"  float akk_s[{n_pairs}], aqk_s[{n_pairs}], dq_s[{window_size}], b_s[{window_size}];",
        "#pragma unroll",
        f"  for (int i = 0; i < {n_pairs}; ++i) {{ "
        f"akk_s[i] = -(akkp[i] + akkp[{pair_stride} + i]); aqk_s[i] = aqkp[i] + aqkp[{pair_stride} + i]; }}",
        "#pragma unroll",
        f"  for (int t = 0; t < {window_size}; ++t) {{ dq_s[t] = dqp[t] + dqp[{diag_stride} + t]; b_s[t] = bp[t]; }}",
        "  __ubuf__ float* vfp = (__ubuf__ float*)v_f.data();",
        "  __ubuf__ float* yp = (__ubuf__ float*)Y_ub.data();",
        "  __ubuf__ float* cp = (__ubuf__ float*)c_ub.data();",
        "  __ubuf__ float* op = (__ubuf__ float*)o_ub.data();",
    ]
    c_decls = ", ".join(f"vc{t}" for t in range(window_size))
    for h_off in (0, 64):
        if per_token_scopes:
            base = 0
            for t in range(window_size):
                off = t * 128 + h_off
                y_q_off = (window_size + t) * 128 + h_off
                lines.append("  __VEC_SCOPE__ {")
                lines.append("    auto pg32 = pset_b32(PAT_ALL);")
                lines.append(f"    pto::RegTensor<float> vc{t}, vv, vp, vo, vs;")
                lines.append(f"    vlds(vv, vfp, {off}, NORM);")
                lines.append(f"    vlds(vp, yp, {off}, NORM);")
                lines.append(f"    vsub(vc{t}, vv, vp, pg32, MODE_ZEROING);")
                for s in range(t):
                    lines.append(f"    vlds(vs, cp, {s * 128 + h_off}, NORM);")
                    lines.append(f"    vaxpy(vc{t}, vs, akk_s[{base + s}], pg32);")
                lines.append(f"    vmuls(vc{t}, vc{t}, b_s[{t}], pg32, MODE_ZEROING);")
                lines.append(f"    vsts(vc{t}, cp, {off}, NORM_B32, pg32);")
                lines.append(f"    vlds(vo, yp, {y_q_off}, NORM);")
                for s in range(t):
                    lines.append(f"    vlds(vs, cp, {s * 128 + h_off}, NORM);")
                    lines.append(f"    vaxpy(vo, vs, aqk_s[{base + s}], pg32);")
                lines.append(f"    vaxpy(vo, vc{t}, dq_s[{t}], pg32);")
                lines.append(f"    vsts(vo, op, {off}, NORM_B32, pg32);")
                lines.append("  }")
                base += t
        else:
            lines.append("  __VEC_SCOPE__ {")
            lines.append("    auto pg32 = pset_b32(PAT_ALL);")
            lines.append(f"    pto::RegTensor<float> {c_decls};")
            lines.append("    pto::RegTensor<float> vv, vp, vo;")
            base = 0
            for t in range(window_size):
                off = t * 128 + h_off
                y_q_off = (window_size + t) * 128 + h_off
                lines.append(f"    vlds(vv, vfp, {off}, NORM);")
                lines.append(f"    vlds(vp, yp, {off}, NORM);")
                lines.append(f"    vsub(vc{t}, vv, vp, pg32, MODE_ZEROING);")
                for s in range(t):
                    lines.append(f"    vaxpy(vc{t}, vc{s}, akk_s[{base + s}], pg32);")
                lines.append(f"    vmuls(vc{t}, vc{t}, b_s[{t}], pg32, MODE_ZEROING);")
                lines.append(f"    vsts(vc{t}, cp, {off}, NORM_B32, pg32);")
                lines.append(f"    vlds(vo, yp, {y_q_off}, NORM);")
                for s in range(t):
                    lines.append(f"    vaxpy(vo, vc{s}, aqk_s[{base + s}], pg32);")
                lines.append(f"    vaxpy(vo, vc{t}, dq_s[{t}], pg32);")
                lines.append(f"    vsts(vo, op, {off}, NORM_B32, pg32);")
                base += t
            lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _make_fold_source(window_size: int) -> str:
    """Vector fold of one FOLD_ROWS-row state window with the decays pushed through.

    S <- S * D + sum_p c[p] outer n[p], where the caller already folded the
    per-position decays into D = prod d and n[p] = key[p] * prod_{q>p} d[q]
    (see _make_push_source). Rows are independent and k is contiguous, so each
    row folds as two 64-lane fp32 vectors; D and n stay fp32 in UB.

    The per-row coefficient c[p][row] has to reach all 64 lanes. Reading it
    with a Scalar UB load serialized the whole fold on the UB->Scalar latency
    (one load per row and position, 256 per window: the fold ran 3x slower
    than the Triton commit it replaces). The broadcast therefore stays on the
    V pipe: vdup builds the row's index vector once, vselr splats the
    coefficient out of the preloaded correction vector, and vmula applies it
    to both halves of the key row.

    The register file only holds 24 vector slots, and a single pass keeps
    3 * window + 6 vectors live, which fills it at window six. A window of
    seven or more therefore folds one half of the HEAD_DIM columns at a
    time: each pass keeps 2 * window + 4 vectors live and still reads and
    writes every state row exactly once.

    The row loop stays rolled. Unrolling it gave every (row, position)
    pair its own gather temporary, because the gather's reinterpret
    forces the destination to memory; the fold then spilled 169 vector
    slots at window six. Rolled, the per-row body reuses one set of
    temporaries and the position loop stays unrolled with its key and
    coefficient loads hoisted out of the row loop.
    """
    lines = [
        "{",
        "  __ubuf__ float* sp = (__ubuf__ float*)state_fold.data();",
        "  __ubuf__ float* dp = (__ubuf__ float*)push_D.data();",
        "  __ubuf__ float* np = (__ubuf__ float*)key_fold.data();",
        "  __ubuf__ float* cp = (__ubuf__ float*)correction_fold.data();",
        "  __ubuf__ int32_t* mp = (__ubuf__ int32_t*)fold_meta.data();",
        "  __ubuf__ float* zp = (__ubuf__ float*)fold_zero.data();",
        "  int fold_len = mp[0];",
        "  int row_base = mp[1];",
    ]
    for pos in range(window_size):
        key_base = f"np + {pos * HEAD_DIM}" if pos else "np"
        corr_base = f"cp + {pos * HEAD_DIM} + row_base" if pos else "cp + row_base"
        # Dead positions read the zero buffer for both operands, so the row
        # loop below stays straight-line: a branch inside it drains the V pipe
        # at every join.
        lines.extend(
            [
                f"  __ubuf__ float* kb{pos} = (fold_len > {pos}) ? ({key_base}) : zp;",
                f"  __ubuf__ float* cb{pos} = (fold_len > {pos}) ? ({corr_base}) : zp;",
            ]
        )
    if window_size > 6:
        # A window of seven or more keeps 3 * window + 6 vectors live in one
        # pass, past the 24-slot register file. Folding one half of the
        # HEAD_DIM columns at a time keeps 2 * window + 4 live and leaves the
        # S traffic unchanged: each half loads and stores its own vector.
        halves = [0, 64]
    else:
        halves = [None]
    for half in halves:
        # The per-position keys and correction rows stay in registers across
        # the row loop.
        if half is None:
            decl = "    pto::RegTensor<float> vs0, vs1, vd0, vd1;"
            key_decl = (
                "    pto::RegTensor<float> "
                + ", ".join(f"vn{pos}{h}" for pos in range(window_size) for h in (0, 1))
                + ";"
            )
        else:
            decl = "    pto::RegTensor<float> vs, vd;"
            key_decl = "    pto::RegTensor<float> " + ", ".join(f"vn{pos}" for pos in range(window_size)) + ";"
        lines.extend(
            [
                "__VEC_SCOPE__ {",
                "    auto pg32 = pset_b32(PAT_ALL);",
                decl,
                key_decl,
                "    pto::RegTensor<float> " + ", ".join(f"vc{pos}" for pos in range(window_size)) + ";",
                "    vector_u32 vidx, vspu;",
            ]
        )
        if half is None:
            lines.extend(
                [
                    "    vlds(vd0, dp, 0, NORM);",
                    "    vlds(vd1, dp, 64, NORM);",
                ]
            )
        else:
            lines.append(f"    vlds(vd, dp, {half}, NORM);")
        for pos in range(window_size):
            if half is None:
                lines.extend(
                    [
                        f"    vlds(vn{pos}0, kb{pos}, 0, NORM);",
                        f"    vlds(vn{pos}1, kb{pos}, 64, NORM);",
                    ]
                )
            else:
                lines.append(f"    vlds(vn{pos}, kb{pos}, {half}, NORM);")
            lines.append(f"    vlds(vc{pos}, cb{pos}, 0, NORM);")
        lines.append(f"    for (uint16_t r = 0; r < {FOLD_ROWS}; ++r) {{")
        off = f"r * {HEAD_DIM}"
        if half is None:
            lines.extend(
                [
                    f"      vlds(vs0, sp, {off}, NORM);",
                    f"      vlds(vs1, sp, {off} + 64, NORM);",
                    "      vmul(vs0, vs0, vd0, pg32, MODE_ZEROING);",
                    "      vmul(vs1, vs1, vd1, pg32, MODE_ZEROING);",
                ]
            )
        else:
            lines.extend(
                [
                    f"      vlds(vs, sp, {off} + {half}, NORM);",
                    "      vmul(vs, vs, vd, pg32, MODE_ZEROING);",
                ]
            )
        lines.append("      vdup(vidx, (uint32_t)r, pg32, MODE_ZEROING);")
        for pos in range(window_size):
            # vselr has no f32 variant, so the gather reads the correction
            # row through its uint32 view and the FMA reads the gather result
            # through its f32 view: register reinterprets, not data movements.
            # The result is consumed in place, without a named f32 copy, so
            # a window of six fits the single pass in the 24-slot file.
            lines.extend(
                [
                    "      {",
                    f"        vselr(vspu, (vector_u32&)vc{pos}, vidx);",
                    (
                        f"        vmula(vs0, (vector_f32&)vspu, vn{pos}0, pg32, MODE_ZEROING);"
                        f"        vmula(vs1, (vector_f32&)vspu, vn{pos}1, pg32, MODE_ZEROING);"
                        if half is None
                        else f"        vmula(vs, (vector_f32&)vspu, vn{pos}, pg32, MODE_ZEROING);"
                    ),
                    "      }",
                ]
            )
        if half is None:
            lines.extend(
                [
                    f"      vsts(vs0, sp, {off}, NORM_B32, pg32);",
                    f"      vsts(vs1, sp, {off} + 64, NORM_B32, pg32);",
                ]
            )
        else:
            lines.append(f"      vsts(vs, sp, {off} + {half}, NORM_B32, pg32);")
        lines.append("    }")
        lines.append("}")
    lines.extend(
        [
            "}",
        ]
    )
    return "\n".join(lines)


def _make_push_source(window_size: int) -> str:
    """Push the pending fold's decays through the probe GEMM.

    The folded state is S * D + sum_p c[p] outer n[p] with D = prod_q d[q] and
    n[p] = key[p] * prod_{q>p} d[q], so for every probe row P[i]:

        P[i] . S_folded = (P[i] * D) . S + sum_p (P[i] . n[p]) c[p]

    The Cube therefore GEMMs the unfolded checkpoint with the scaled probes
    and never waits for the fold; the Vector adds the rank-len correction to
    Y when it arrives (kda_apply_correction). This function computes D and
    n in place, stores t1[p][i] = P[i] . n[p], and scales P by D.
    """
    # Only the 2 * window_size live probe rows take part; the GEMM pads the
    # tile out to its 16-row multiple with zeros that must stay zero.
    probe_rows = 2 * window_size
    # Rows are padded to 32 bytes so the apply's per-row vector load of the
    # transposed table stays aligned for every window size.
    t1_row = (window_size + 7) // 8 * 8
    lines = [
        "{",
        "  __ubuf__ float* Pp = (__ubuf__ float*)P_ub.data();",
        "  __ubuf__ float* dp = (__ubuf__ float*)decay_fold.data();",
        "  __ubuf__ float* np = (__ubuf__ float*)key_fold.data();",
        "  __ubuf__ float* Dp = (__ubuf__ float*)push_D.data();",
        "  __ubuf__ float* tp = (__ubuf__ float*)t1.data();",
        "  __ubuf__ int32_t* mp = (__ubuf__ int32_t*)push_meta.data();",
        "  int fold_len = mp[0];",
        "__VEC_SCOPE__ {",
        "  auto pg32 = pset_b32(PAT_ALL);",
        "  pto::RegTensor<float> vd0, vd1, vn0, vn1, vr0, vr1;",
        "  vdup(vr0, 1.0f, pg32, MODE_ZEROING);",
        "  vdup(vr1, 1.0f, pg32, MODE_ZEROING);",
    ]
    # n[p] <- n[p] * prod_{q>p} d[q]; the running product ends at D.
    for pos in reversed(range(window_size)):
        off = pos * HEAD_DIM
        lines.extend(
            [
                f"  if (fold_len > {pos}) {{",
                f"    vlds(vd0, dp, {off}, NORM);",
                f"    vlds(vd1, dp, {off + 64}, NORM);",
                f"    vlds(vn0, np, {off}, NORM);",
                f"    vlds(vn1, np, {off + 64}, NORM);",
                "    vmul(vn0, vn0, vr0, pg32, MODE_ZEROING);",
                "    vmul(vn1, vn1, vr1, pg32, MODE_ZEROING);",
                f"    vsts(vn0, np, {off}, NORM_B32, pg32);",
                f"    vsts(vn1, np, {off + 64}, NORM_B32, pg32);",
                "    vmul(vr0, vr0, vd0, pg32, MODE_ZEROING);",
                "    vmul(vr1, vr1, vd1, pg32, MODE_ZEROING);",
                "  }",
            ]
        )
    lines.extend(
        [
            "  vsts(vr0, Dp, 0, NORM_B32, pg32);",
            "  vsts(vr1, Dp, 64, NORM_B32, pg32);",
            "}",
            "__VEC_SCOPE__ {",
            "  auto pg32 = pset_b32(PAT_ALL);",
            "  uint32_t one = 1;",
            "  auto pg1 = pto::CreatePredicate<float>(one);",
            "  pto::RegTensor<float> vn0, vn1, vp0, vp1, vt0, vt1, vs0;",
            # Dead positions get an explicit zero column. The apply gathers
            # a whole t1 row and multiplies every position by its (zeroed)
            # correction, which relies on 0 * t1 == 0; a never-written slot
            # holds whatever the UB last carried, and a NaN there poisons the
            # whole Y row even though the position is dead.
            "  pto::RegTensor<float> vz;",
            "  vdup(vz, 0.0f, pg32, MODE_ZEROING);",
        ]
    )
    # Window nine doubles the probe tile, and unrolling its row loop would
    # emit 162 copies of the dot-product body. Past the 16-row tile the loop
    # stays rolled and computes its row offsets at runtime.
    rolled_rows = probe_rows > PROBE_ROWS

    def row_offset(r, pitch):
        return f"r * {pitch}" if rolled_rows else str(r * pitch)

    def dot_rows(r):
        return [
            f"    vlds(vp0, Pp, {row_offset(r, HEAD_DIM)}, NORM);",
            f"    vlds(vp1, Pp, {row_offset(r, HEAD_DIM)} + 64, NORM);",
            "    vmul(vt0, vp0, vn0, pg32, MODE_ZEROING);",
            "    vmul(vt1, vp1, vn1, pg32, MODE_ZEROING);",
            # The dot product sums every column, so the two half products
            # can be added lane-wise before a single reduction. That keeps
            # the half-and-half add on the V pipe instead of a Scalar loop
            # over the scratch buffer, which serialized on UB->Scalar latency.
            "    vadd(vt0, vt0, vt1, pg32, MODE_ZEROING);",
            "    vcadd(vs0, vt0, pg32, MODE_ZEROING);",
            f"    vsts(vs0, tp, {row_offset(r, t1_row)} + {pos}, ONEPT_B32, pg1);",
        ]

    for pos in range(window_size):
        off = pos * HEAD_DIM
        lines.extend(
            [f"  if (fold_len > {pos}) {{", f"    vlds(vn0, np, {off}, NORM);", f"    vlds(vn1, np, {off + 64}, NORM);"]
        )
        if rolled_rows:
            lines.append(f"    for (uint16_t r = 0; r < {probe_rows}; ++r) {{")
            lines.extend(dot_rows(0))
            lines.append("    }")
        else:
            for r in range(probe_rows):
                lines.extend(dot_rows(r))
        lines.append("  } else {")
        if rolled_rows:
            lines.append(f"    for (uint16_t r = 0; r < {probe_rows}; ++r) {{")
            lines.append(f"      vsts(vz, tp, r * {t1_row} + {pos}, ONEPT_B32, pg1);")
            lines.append("    }")
        else:
            lines.extend(f"    vsts(vz, tp, {r * t1_row + pos}, ONEPT_B32, pg1);" for r in range(probe_rows))
        lines.append("  }")
    lines.extend(
        [
            "}",
            "__VEC_SCOPE__ {",
            "  auto pg32 = pset_b32(PAT_ALL);",
            "  pto::RegTensor<float> vd0, vd1, vp0, vp1;",
            "  vlds(vd0, Dp, 0, NORM);",
            "  vlds(vd1, Dp, 64, NORM);",
        ]
    )
    for r in range(2 * window_size):
        prow = r * HEAD_DIM
        lines.extend(
            [
                f"  vlds(vp0, Pp, {prow}, NORM);",
                f"  vlds(vp1, Pp, {prow + 64}, NORM);",
                "  vmul(vp0, vp0, vd0, pg32, MODE_ZEROING);",
                "  vmul(vp1, vp1, vd1, pg32, MODE_ZEROING);",
                f"  vsts(vp0, Pp, {prow}, NORM_B32, pg32);",
                f"  vsts(vp1, Pp, {prow + 64}, NORM_B32, pg32);",
            ]
        )
    lines.extend(["}", "}"])
    return "\n".join(lines)


def _make_apply_source(window_size: int) -> str:
    """Add the pushed-through correction to one task's probe GEMM output.

    Y[i] += sum_p t1[p][i] * c[p] over the 2 * window live probe rows.

    t1 is stored transposed, as (2 * window) rows of window multipliers, so
    the per-row scalars stay on the V pipe: one load covers the whole row and
    vselr splats out the multiplier a position needs, the same broadcast the
    fold uses for its coefficients. Dead positions read the zero buffer,
    which keeps the row loop free of branches.

    The loops stay rolled and share one vector scope with a single set of
    temporaries: unrolling them gave every (row, position) pair its own
    named vector, which spilled 24 vector slots, exactly the VF stack limit,
    as soon as the window reached five.
    """
    t1_row = (window_size + 7) // 8 * 8
    lines = [
        "{",
        "  __ubuf__ float* yp = (__ubuf__ float*)Y_ub.data();",
        "  __ubuf__ float* cp = (__ubuf__ float*)correction_fold.data();",
        "  __ubuf__ float* tp = (__ubuf__ float*)t1.data();",
        "  __ubuf__ float* zp = (__ubuf__ float*)zero.data();",
        "  __ubuf__ int32_t* mp = (__ubuf__ int32_t*)push_meta.data();",
        "  int fold_len = mp[0];",
        "  __VEC_SCOPE__ {",
        "    auto pg32 = pset_b32(PAT_ALL);",
        "    pto::RegTensor<float> vy, vc, vt;",
        "    vector_u32 vtu, vidx, vspu;",
        "    vector_f32 vsp;",
        "    for (uint16_t h = 0; h < 2; ++h) {",
        "      int h_off = h * 64;",
        f"      for (uint16_t r = 0; r < {2 * window_size}; ++r) {{",
        f"        vlds(vt, tp, r * {t1_row}, NORM);",
        "        vtu = *(vector_u32*)(&vt);",
        f"        vlds(vy, yp, r * {HEAD_DIM} + h_off, NORM);",
        f"        for (uint16_t p = 0; p < {window_size}; ++p) {{",
        f"          __ubuf__ float* cb = (fold_len > p) ? (cp + p * {HEAD_DIM}) : zp;",
        "          vlds(vc, cb, h_off, NORM);",
        "          vdup(vidx, (uint32_t)p, pg32, MODE_ZEROING);",
        "          vselr(vspu, vtu, vidx);",
        "          vsp = *(vector_f32*)(&vspu);",
        "          vmula(vy, vsp, vc, pg32, MODE_ZEROING);",
        "        }",
        f"        vsts(vy, yp, r * {HEAD_DIM} + h_off, NORM_B32, pg32);",
        "      }",
        "    }",
        "  }",
        "}",
    ]
    return "\n".join(lines)


def _source_function(name, code, parameters):
    native = (
        code.replace(".data()", "")
        .replace("pto::RegTensor<float>", "vector_f32")
        .replace("pto::RegTensor<bfloat16_t>", "vector_bf16")
        .replace("pto::CreatePredicate<float>(one)", "pset_b32(PAT_VL1)")
    )
    args = ", ".join("__ubuf__ " + dtype + "* " + name for name, dtype in parameters)
    return "__aicore__ inline void " + name + "(" + args + ") {\n" + native + "\n}\n"


def _make_kda_verify_kernel(
    batch_size: int,
    window_size: int,
    num_heads: int,
    state_row_stride: int,
    use_lower_bound: bool,
    num_cube_cores: int,
    packed_qkv: bool = False,
    index_stride: int = 1,
    gate_token_stride: int = 0,
    use_replay: bool = False,
    record_capacity: int = 0,
):
    import tilelang.ascend.language as T

    probe_rows = _probe_rows(window_size)
    pair_stride, diag_stride = _gram_strides(window_size)

    @T.macro
    def _cast(dst, src, count):
        dst_flat = T.reshape(dst, (count,))
        src_flat = T.reshape(src, (count,))
        with T.SimtVF(threads=SIMT_THREADS):
            for i in T.Parallel(count):
                dst_flat[i] = T.Cast(dst.dtype, src_flat[i])

    @T.macro
    def _fill(dst, value):
        count = 1
        for dim in dst.shape:
            count *= dim
        flat = T.reshape(dst, (count,))
        with T.SimtVF(threads=SIMT_THREADS):
            for i in T.Parallel(count):
                flat[i] = T.Cast(dst.dtype, value)

    @T.macro
    def _exp(dst, src):
        with T.SimtVF(threads=SIMT_THREADS):
            for i in T.Parallel(src.shape[0]):
                dst[i] = T.exp(src[i])

    @T.macro
    def _sigmoid(dst, src):
        count = src.shape[0] * src.shape[1]
        dst_flat = T.reshape(dst, (count,))
        src_flat = T.reshape(src, (count,))
        with T.SimtVF(threads=SIMT_THREADS):
            for i in T.Parallel(count):
                dst_flat[i] = 1 / (1 + T.exp(-src_flat[i]))

    @T.macro
    def _prefetch_state(src, indices, tid, tile, heads, row_stride, null_id):
        page = indices[tid // heads]
        # Every task's checkpoint is GEMMed as is: the pending fold is pushed
        # through the probes (see _make_push_source), so the Cube never waits
        # for the Vector's fold and prefetches two pairs ahead like the stock path.
        if page > null_id:
            row = page * row_stride + tid % heads * HEAD_DIM
            T.copy(src[row : row + HEAD_DIM, 0:HEAD_DIM], tile)

    @T.macro
    def _fold_load(src, state_row, first, second, first_flag, second_flag, base):
        # Two adjacent windows of a task are loaded together, as soon as its
        # Cube token arrives and long before the V pipe folds them. Each
        # buffer owns an MTE3->MTE2 flag: a load waits for the writeback that
        # last used the buffer, and the writeback releases it. The waits ride
        # the MTE2 pipe, so they never block the Scalar or the V pipe.
        T.ascend_wait_flag("MTE3_MTE2", first_flag)
        T.copy(src[state_row + base : state_row + base + FOLD_ROWS, 0:HEAD_DIM], first)
        T.ascend_set_flag("MTE2_V", 6)
        T.ascend_wait_flag("MTE3_MTE2", second_flag)
        T.copy(src[state_row + base + FOLD_ROWS : state_row + base + 2 * FOLD_ROWS, 0:HEAD_DIM], second)
        T.ascend_set_flag("MTE2_V", 6)

    @T.macro
    def _fold_run(src, state_row, buf, buf_flag, row_base, corr, meta, push_d, keys, zero, fold_len):
        T.ascend_wait_flag("MTE2_V", 6)
        meta[0] = fold_len
        meta[1] = row_base
        T.evaluate(
            T.call_extern(
                "handle",
                "kda_fold",
                T.access_ptr(buf, "rw"),
                T.access_ptr(push_d, "rw"),
                T.access_ptr(keys, "rw"),
                T.access_ptr(corr, "rw"),
                T.access_ptr(meta, "rw"),
                T.access_ptr(zero, "r"),
            )
        )
        T.ascend_set_flag("V_MTE3", 8)
        T.ascend_wait_flag("V_MTE3", 8)
        T.copy(
            buf,
            src[state_row + row_base : state_row + row_base + FOLD_ROWS, 0:HEAD_DIM],
        )
        T.ascend_set_flag("MTE3_MTE2", buf_flag)

    @T.macro
    def _fold_task(src, row, first, second, flag0, flag1, corr, meta, push_d, keys, zero, fold_len):
        # One task folds its HEAD_DIM state rows in two rounds of two
        # FOLD_ROWS windows. The second round's loads wait on the flags the
        # first round's writebacks set, so they reuse the buffers it released.
        _fold_load(src, row, first, second, flag0, flag1, 0)
        _fold_run(src, row, first, flag0, 0, corr, meta, push_d, keys, zero, fold_len)
        _fold_run(src, row, second, flag1, FOLD_ROWS, corr, meta, push_d, keys, zero, fold_len)
        _fold_load(src, row, first, second, flag0, flag1, 2 * FOLD_ROWS)
        _fold_run(src, row, first, flag0, 2 * FOLD_ROWS, corr, meta, push_d, keys, zero, fold_len)
        _fold_run(src, row, second, flag1, 3 * FOLD_ROWS, corr, meta, push_d, keys, zero, fold_len)

    @T.macro
    def _push_task(
        probe,
        decay,
        keys,
        corr_gm,
        corr_ub,
        record,
        head,
        decay_fold,
        key_fold,
        decay_f32,
        key_f32,
        push_d,
        scratch,
        t1,
        meta,
        fold_len,
    ):
        T.copy(decay[record, head, 0:window_size, 0:HEAD_DIM], decay_fold)
        T.copy(keys[record, head, 0:window_size, 0:HEAD_DIM], key_fold)
        T.copy(corr_gm[record, head, 0:window_size, 0:HEAD_DIM], corr_ub)
        # The Scalar reads the correction and the V pipe casts both records.
        T.ascend_set_flag("MTE2_V", 5)
        T.ascend_set_flag("MTE2_S", 5)
        T.ascend_wait_flag("MTE2_V", 5)
        T.ascend_wait_flag("MTE2_S", 5)
        _cast(decay_f32, decay_fold, window_size * HEAD_DIM)
        _cast(key_f32, key_fold, window_size * HEAD_DIM)
        meta[0] = fold_len
        T.evaluate(
            T.call_extern(
                "handle",
                "kda_push_prepare",
                T.access_ptr(probe, "rw"),
                T.access_ptr(decay_f32, "rw"),
                T.access_ptr(key_f32, "rw"),
                T.access_ptr(push_d, "rw"),
                T.access_ptr(scratch, "rw"),
                T.access_ptr(t1, "rw"),
                T.access_ptr(meta, "rw"),
            )
        )

    # Compile-time pair ranges make the Cube and both AIV credit counts agree.
    assert 2 <= window_size <= MAX_VERIFY_WINDOW
    assert batch_size > 0 and num_heads > 0 and state_row_stride >= num_heads * HEAD_DIM
    state_total_rows = T.dynamic("state_total_rows")
    total_tasks = batch_size * num_heads
    pairs_total = (total_tasks + 1) // 2
    actual_aic = min(num_cube_cores, pairs_total)
    base_pairs = pairs_total // actual_aic
    rem_pairs = pairs_total % actual_aic
    even_tasks = total_tasks % 2 == 0
    scalar_pitch = (num_heads + BETA_ALIGNMENT - 1) // BETA_ALIGNMENT * BETA_ALIGNMENT
    # A 2D MTE copy needs both row strides on a 32-byte boundary. The beta
    # source rows are num_heads bf16, so only a 16-head multiple is aligned;
    # other head counts read the scalars instead of relying on padding.
    BETA_BLOCK_COPY = num_heads % BETA_ALIGNMENT == 0
    qkv_heads = 3 * num_heads if packed_qkv else num_heads
    k_head_off = num_heads if packed_qkv else 0
    v_head_off = 2 * num_heads if packed_qkv else 0
    PACK_SOURCE = _make_record_pack_source(window_size)
    PREPROCESS_SOURCE = _make_preprocess_source(window_size, use_lower_bound)
    GRAM_SOURCE = _make_gram_source(window_size)
    SOLVE_SOURCE = _make_correction_solve_source(window_size)
    FOLD_SOURCE = _make_fold_source(window_size)
    PUSH_SOURCE = _make_push_source(window_size)
    APPLY_SOURCE = _make_apply_source(window_size)
    source = ""
    gate_token_stride = gate_token_stride or num_heads * HEAD_DIM
    source = source + _source_function(
        "kda_pack_records",
        PACK_SOURCE,
        [("k_bf", "bfloat16_t"), ("k_out_bf", "bfloat16_t")],
    )
    source = source + _source_function(
        "kda_preprocess",
        PREPROCESS_SOURCE,
        [
            ("s_args", "float"),
            ("q_f", "float"),
            ("k_f", "float"),
            ("q_hat", "float"),
            ("k_hat", "float"),
            ("g_raw", "float"),
            ("dt_ub", "float"),
            ("G_ub", "float"),
            ("P_ub", "float"),
        ],
    )
    source = source + _source_function(
        "kda_gram",
        GRAM_SOURCE,
        [
            ("G_ub", "float"),
            ("k_hat", "float"),
            ("q_hat", "float"),
            ("akk", "float"),
            ("aqk", "float"),
            ("diag", "float"),
        ],
    )
    source = source + _source_function(
        "kda_solve",
        SOLVE_SOURCE,
        [
            ("akk", "float"),
            ("aqk", "float"),
            ("diag", "float"),
            ("beta_cur", "float"),
            ("v_f", "float"),
            ("Y_ub", "float"),
            ("c_ub", "float"),
            ("o_ub", "float"),
        ],
    )
    source = source + _source_function(
        "kda_fold",
        FOLD_SOURCE,
        [
            ("state_fold", "float"),
            ("push_D", "float"),
            ("key_fold", "float"),
            ("correction_fold", "float"),
            ("fold_meta", "int32_t"),
            ("fold_zero", "float"),
        ],
    )
    source = source + _source_function(
        "kda_push_prepare",
        PUSH_SOURCE,
        [
            ("P_ub", "float"),
            ("decay_fold", "float"),
            ("key_fold", "float"),
            ("push_D", "float"),
            ("push_scratch", "float"),
            ("t1", "float"),
            ("push_meta", "int32_t"),
        ],
    )
    source = source + _source_function(
        "kda_apply_correction",
        APPLY_SOURCE,
        [
            ("Y_ub", "float"),
            ("correction_fold", "float"),
            ("t1", "float"),
            ("zero", "float"),
            ("push_meta", "int32_t"),
        ],
    )
    total_tokens = T.dynamic("total_tokens")
    record_rows = record_capacity or batch_size

    @T.prim_func
    def kda_recoverssm_verify_cube(
        q_ptr: T.Tensor((1, total_tokens, qkv_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        k_ptr: T.Tensor((1, total_tokens, qkv_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        v_ptr: T.Tensor((1, total_tokens, qkv_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        raw_gate_ptr: T.StridedTensor(  # type: ignore[valid-type]
            (1, total_tokens, num_heads, HEAD_DIM),
            (total_tokens * gate_token_stride, gate_token_stride, HEAD_DIM, 1),
            "bfloat16",
        ),
        raw_beta_ptr: T.Tensor((1, total_tokens, num_heads), "bfloat16"),  # type: ignore[valid-type]
        a_log_ptr: T.Tensor((num_heads,), "float32"),  # type: ignore[valid-type]
        dt_bias_ptr: T.Tensor((num_heads, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        checkpoint_ptr: T.Tensor((state_total_rows, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        correction_ptr: T.Tensor((record_rows, num_heads, window_size, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        key_gate_ptr: T.Tensor((record_rows, num_heads, window_size, 2 * HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        out_ptr: T.Tensor((1, total_tokens, num_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        decay_ptr: T.Tensor((record_rows, num_heads, window_size, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        normalized_key_ptr: T.Tensor((record_rows, num_heads, window_size, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        query_start_ptr: T.Tensor((batch_size + 1,), "int32"),  # type: ignore[valid-type]
        state_indices_ptr: T.StridedTensor((batch_size,), (index_stride,), "int32"),  # type: ignore[valid-type]
        probe_workspace_ptr: T.Tensor((actual_aic * 2, 2, probe_rows, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        projection_workspace_ptr: T.Tensor((actual_aic * 2, 2, probe_rows, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        replay_rows_ptr: T.StridedTensor((batch_size,), (1,), "int32"),  # type: ignore[valid-type]
        replay_lens_ptr: T.StridedTensor((batch_size,), (1,), "int32"),  # type: ignore[valid-type]
        lower_bound: T.float32,
        null_block_id: T.int32,
    ):
        with T.Kernel(actual_aic) as cube_id:
            # Four L1 checkpoints prefetch two pairs ahead; two slots carry P/Y.
            T.import_source(source)
            P_l1_0 = T.alloc_l1((probe_rows, HEAD_DIM), "float32")
            P_l1_1 = T.alloc_l1((probe_rows, HEAD_DIM), "float32")
            S_l1_0 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float32")
            S_l1_1 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float32")
            S_l1_2 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float32")
            S_l1_3 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float32")
            Y_l0_0 = T.alloc_l0c((probe_rows, HEAD_DIM), "float32")
            Y_l0_1 = T.alloc_l0c((probe_rows, HEAD_DIM), "float32")
            a_all_ub = T.alloc_shared((scalar_pitch,), "float32")
            a_exp_all_ub = T.alloc_shared((scalar_pitch,), "float32")
            beta_b_bf = T.alloc_shared((window_size, scalar_pitch), "bfloat16")
            beta_b_f = T.alloc_shared((window_size, scalar_pitch), "float32")
            beta_b_sig = T.alloc_shared((window_size, scalar_pitch), "float32")
            q_bf_0 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            k_bf_0 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            v_bf_0 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            g_bf_0 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            dt_ub_0 = T.alloc_shared((1, HEAD_DIM), "float32")
            q_bf_1 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            k_bf_1 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            v_bf_1 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            g_bf_1 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            dt_ub_1 = T.alloc_shared((1, HEAD_DIM), "float32")
            k_out_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            o_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            zero_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            q_f = T.alloc_shared((window_size, HEAD_DIM), "float32")
            k_f = T.alloc_shared((window_size, HEAD_DIM), "float32")
            q_hat = T.alloc_shared((window_size, HEAD_DIM), "float32")
            k_hat = T.alloc_shared((window_size, HEAD_DIM), "float32")
            v_f_0 = T.alloc_shared((window_size, HEAD_DIM), "float32")
            v_f_1 = T.alloc_shared((window_size, HEAD_DIM), "float32")
            g_raw = T.alloc_shared((window_size, HEAD_DIM), "float32")
            G_ub = T.alloc_shared((window_size, HEAD_DIM), "float32")
            P_ub = T.alloc_shared((probe_rows, HEAD_DIM), "float32")
            Y_ub = T.alloc_shared((probe_rows, HEAD_DIM), "float32")
            c_ub = T.alloc_shared((window_size, HEAD_DIM), "float32")
            o_ub = T.alloc_shared((window_size, HEAD_DIM), "float32")
            akk_0 = T.alloc_shared((2 * pair_stride,), "float32")
            aqk_0 = T.alloc_shared((2 * pair_stride,), "float32")
            diag_0 = T.alloc_shared((2 * diag_stride,), "float32")
            akk_1 = T.alloc_shared((2 * pair_stride,), "float32")
            aqk_1 = T.alloc_shared((2 * pair_stride,), "float32")
            diag_1 = T.alloc_shared((2 * diag_stride,), "float32")
            beta_cur = T.alloc_shared((16,), "float32")
            decay_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            key_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            if use_replay:
                replay_rows_ub = T.alloc_shared((batch_size,), "int32")
                replay_lens_ub = T.alloc_shared((batch_size,), "int32")
                # A task's whole checkpoint is loaded into two FOLD_ROWS
                # windows before the V pipe folds it; two task slots (four
                # buffers) rotate so a load only waits on the writeback of
                # the task two iterations back. The folded rows go straight back to GM
                # (the Cube GEMMs the unfolded checkpoint with decay-scaled
                # probes instead).
                state_fold_0 = T.alloc_shared((FOLD_ROWS, HEAD_DIM), "float32")
                state_fold_1 = T.alloc_shared((FOLD_ROWS, HEAD_DIM), "float32")
                state_fold_2 = T.alloc_shared((FOLD_ROWS, HEAD_DIM), "float32")
                state_fold_3 = T.alloc_shared((FOLD_ROWS, HEAD_DIM), "float32")
                # The pending record lives per slot: the solve of pair p-1
                # applies its correction while pair p loads its own record.
                correction_fold_0 = T.alloc_shared((window_size, HEAD_DIM), "float32")
                correction_fold_1 = T.alloc_shared((window_size, HEAD_DIM), "float32")
                decay_fold = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
                normalized_key_fold = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
                decay_fold_f32 = T.alloc_shared((window_size, HEAD_DIM), "float32")
                key_fold_f32 = T.alloc_shared((window_size, HEAD_DIM), "float32")
                push_D = T.alloc_shared((HEAD_DIM,), "float32")
                push_rows = 2 * window_size
                push_scratch = T.alloc_shared((window_size * 2 * push_rows,), "float32")
                # apply loads t1 with one 64-lane vlds, so the table is padded
                # to a full vector even though only 2 * window rows are live.
                # The apply gathers one 64-lane vector per probe row, so the
                # table needs one vector of tail padding past its last row.
                t1_row = (window_size + 7) // 8 * 8
                t1_0 = T.alloc_shared((2 * window_size * t1_row + 64,), "float32")
                t1_1 = T.alloc_shared((2 * window_size * t1_row + 64,), "float32")
                fold_meta = T.alloc_shared((4,), "int32")
                push_meta_0 = T.alloc_shared((4,), "int32")
                push_meta_1 = T.alloc_shared((4,), "int32")
                # Zero key rows for the positions a short fold does not use.
                fold_zero = T.alloc_shared((HEAD_DIM,), "float32")
            s_args = T.alloc_shared((16,), "float32")
            s_meta = T.alloc_shared((16,), "int32")
            my_pairs = base_pairs if rem_pairs == 0 else base_pairs + T.if_then_else(cube_id < rem_pairs, 1, 0)
            pair_start = (
                cube_id * base_pairs
                if rem_pairs == 0
                else cube_id * base_pairs + T.if_then_else(cube_id < rem_pairs, cube_id, rem_pairs)
            )
            with T.Cube():
                # FIX completion releases each accumulator before the next GEMM.
                T.ascend_set_flag("FIX_M", 0)
                T.ascend_set_flag("FIX_M", 1)
                pt0_0 = 2 * pair_start
                _prefetch_state(
                    checkpoint_ptr,
                    state_indices_ptr,
                    pt0_0,
                    S_l1_0,
                    num_heads,
                    state_row_stride,
                    null_block_id,
                )
                pt1_0 = pt0_0 + 1
                if even_tasks or pt1_0 < total_tasks:
                    _prefetch_state(
                        checkpoint_ptr,
                        state_indices_ptr,
                        pt1_0,
                        S_l1_1,
                        num_heads,
                        state_row_stride,
                        null_block_id,
                    )
                if use_replay:
                    # The Vector's fold writes pair `pair_start` back to GM
                    # only after this token: its MTE3 waits for the MTE2 pipe,
                    # so the token rides that pipe and means "both tiles landed".
                    T.ascend_cross_core_set_flag(2, "PIPE_MTE2", 6)
                if my_pairs > 1:
                    pt0_1 = 2 * (pair_start + 1)
                    _prefetch_state(
                        checkpoint_ptr,
                        state_indices_ptr,
                        pt0_1,
                        S_l1_2,
                        num_heads,
                        state_row_stride,
                        null_block_id,
                    )
                    pt1_1 = pt0_1 + 1
                    if even_tasks or pt1_1 < total_tasks:
                        _prefetch_state(
                            checkpoint_ptr,
                            state_indices_ptr,
                            pt1_1,
                            S_l1_3,
                            num_heads,
                            state_row_stride,
                            null_block_id,
                        )
                    if use_replay:
                        T.ascend_cross_core_set_flag(2, "PIPE_MTE2", 6)
                for p in T.serial(my_pairs):
                    buffer_slot = p % 2
                    tid0 = 2 * (pair_start + p)
                    tid1 = tid0 + 1
                    s0 = state_indices_ptr[tid0 // num_heads]
                    valid0 = s0 > null_block_id
                    valid1 = (
                        state_indices_ptr[tid1 // num_heads] > null_block_id
                        if even_tasks
                        else T.if_then_else(
                            tid1 < total_tasks,
                            state_indices_ptr[T.min(tid1, total_tasks - 1) // num_heads] > null_block_id,
                            False,
                        )
                    )
                    if buffer_slot == 0:
                        T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 0)
                    else:
                        T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 1)
                    if valid0:
                        T.copy(probe_workspace_ptr[cube_id * 2, buffer_slot, 0:probe_rows, 0:HEAD_DIM], P_l1_0)
                        T.ascend_set_flag("MTE2_MTE1", 0)
                    if valid1:
                        T.copy(probe_workspace_ptr[cube_id * 2 + 1, buffer_slot, 0:probe_rows, 0:HEAD_DIM], P_l1_1)
                        T.ascend_set_flag("MTE2_MTE1", 1)
                    if valid0:
                        T.ascend_wait_flag("MTE2_MTE1", 0)
                        T.ascend_wait_flag("FIX_M", 0)
                        if buffer_slot == 0:
                            T.gemm(P_l1_0, S_l1_0, Y_l0_0, transpose_B=True, clear_accum=True)
                        else:
                            T.gemm(P_l1_0, S_l1_2, Y_l0_0, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("MTE1_MTE2", 0)
                        T.ascend_set_flag("M_FIX", 0)
                        T.ascend_wait_flag("MTE1_MTE2", 0)
                    # The tile this GEMM just released is refilled for pair p+2.
                    if p + 2 < my_pairs:
                        ntid0 = tid0 + 4
                        if buffer_slot == 0:
                            _prefetch_state(
                                checkpoint_ptr,
                                state_indices_ptr,
                                ntid0,
                                S_l1_0,
                                num_heads,
                                state_row_stride,
                                null_block_id,
                            )
                        else:
                            _prefetch_state(
                                checkpoint_ptr,
                                state_indices_ptr,
                                ntid0,
                                S_l1_2,
                                num_heads,
                                state_row_stride,
                                null_block_id,
                            )
                    if valid0:
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(Y_l0_0, projection_workspace_ptr[cube_id * 2, buffer_slot, 0:probe_rows, 0:HEAD_DIM])
                        T.ascend_set_flag("FIX_M", 0)
                    if valid1:
                        T.ascend_wait_flag("MTE2_MTE1", 1)
                        T.ascend_wait_flag("FIX_M", 1)
                        if buffer_slot == 0:
                            T.gemm(P_l1_1, S_l1_1, Y_l0_1, transpose_B=True, clear_accum=True)
                        else:
                            T.gemm(P_l1_1, S_l1_3, Y_l0_1, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("MTE1_MTE2", 1)
                        T.ascend_set_flag("M_FIX", 1)
                        T.ascend_wait_flag("MTE1_MTE2", 1)
                    if p + 2 < my_pairs:
                        ntid1 = tid1 + 4
                        if even_tasks or ntid1 < total_tasks:
                            if buffer_slot == 0:
                                _prefetch_state(
                                    checkpoint_ptr,
                                    state_indices_ptr,
                                    ntid1,
                                    S_l1_1,
                                    num_heads,
                                    state_row_stride,
                                    null_block_id,
                                )
                            else:
                                _prefetch_state(
                                    checkpoint_ptr,
                                    state_indices_ptr,
                                    ntid1,
                                    S_l1_3,
                                    num_heads,
                                    state_row_stride,
                                    null_block_id,
                                )
                        # One token per pair, whether or not its second task
                        # exists: each AIV consumes one per iteration.
                        if use_replay:
                            T.ascend_cross_core_set_flag(2, "PIPE_MTE2", 6)
                    if valid1:
                        T.ascend_wait_flag("M_FIX", 1)
                        T.copy(Y_l0_1, projection_workspace_ptr[cube_id * 2 + 1, buffer_slot, 0:probe_rows, 0:HEAD_DIM])
                        T.ascend_set_flag("FIX_M", 1)
                    if buffer_slot == 0:
                        T.ascend_cross_core_set_flag(2, "PIPE_FIX", 2)
                    else:
                        T.ascend_cross_core_set_flag(2, "PIPE_FIX", 3)
                T.ascend_wait_flag("FIX_M", 0)
                T.ascend_wait_flag("FIX_M", 1)
            with T.Vector(2) as vector_id:
                # Keep per-layer UB state independent on the two physical AIVs.
                q_hat[0, 0] = T.float32(0.0)
                k_hat[0, 0] = T.float32(0.0)
                G_ub[0, 0] = T.float32(0.0)
                akk_0[0] = T.float32(0.0)
                aqk_0[0] = T.float32(0.0)
                diag_0[0] = T.float32(0.0)
                akk_1[0] = T.float32(0.0)
                aqk_1[0] = T.float32(0.0)
                diag_1[0] = T.float32(0.0)
                if use_lower_bound:
                    s_args[1] = lower_bound
                else:
                    s_args[1] = T.float32(0.0)
                s_meta[0] = T.int32(-1)
                s_meta[1] = T.int32(0)
                s_meta[2] = T.int32(0)
                if scalar_pitch != num_heads:
                    _fill(a_all_ub, 0)
                    _fill(beta_b_bf, 0)
                    T.ascend_set_flag("V_MTE2", 5)
                    T.ascend_wait_flag("V_MTE2", 5)
                T.copy(a_log_ptr[0:num_heads], a_all_ub[0:num_heads])
                T.ascend_set_flag("MTE2_V", 3)
                if 2 * window_size < probe_rows:
                    _fill(P_ub, T.float32(0.0))
                T.ascend_set_flag("V_MTE2", 0)
                T.ascend_set_flag("V_MTE2", 2)
                T.ascend_set_flag("V_MTE2", 1)
                T.ascend_set_flag("MTE3_V", 0)
                T.ascend_set_flag("MTE3_V", 1)
                T.ascend_set_flag("MTE3_V", 2)
                T.ascend_set_flag("MTE3_V", 3)
                T.ascend_set_flag("S_V", 3)
                T.ascend_set_flag("S_V", 4)
                tid_init = 2 * pair_start + vector_id
                if even_tasks or tid_init < total_tasks:
                    b_init = tid_init // num_heads
                    h_init = tid_init % num_heads
                    s_init = state_indices_ptr[b_init]
                    if s_init > null_block_id:
                        bos_init = query_start_ptr[b_init]
                        qlen_init = query_start_ptr[b_init + 1] - bos_init
                        T.ascend_wait_flag("V_MTE2", 0)
                        T.copy(dt_bias_ptr[h_init : h_init + 1, 0:HEAD_DIM], dt_ub_0)
                        if qlen_init == window_size:
                            T.copy(q_ptr[0, bos_init : bos_init + window_size, h_init, 0:HEAD_DIM], q_bf_0)
                            T.copy(k_ptr[0, bos_init : bos_init + window_size, h_init + k_head_off, 0:HEAD_DIM], k_bf_0)
                            T.copy(v_ptr[0, bos_init : bos_init + window_size, h_init + v_head_off, 0:HEAD_DIM], v_bf_0)
                            T.copy(raw_gate_ptr[0, bos_init : bos_init + window_size, h_init, 0:HEAD_DIM], g_bf_0)
                        else:
                            _fill(q_bf_0, 0)
                            _fill(k_bf_0, 0)
                            _fill(v_bf_0, 0)
                            _fill(g_bf_0, 0)
                            T.ascend_set_flag("V_MTE2", 5)
                            T.ascend_wait_flag("V_MTE2", 5)
                            for t in T.serial(window_size):
                                if t < qlen_init:
                                    T.copy(q_ptr[0, bos_init + t, h_init, 0:HEAD_DIM], q_bf_0[t, 0:HEAD_DIM])
                                    T.copy(
                                        k_ptr[0, bos_init + t, h_init + k_head_off, 0:HEAD_DIM], k_bf_0[t, 0:HEAD_DIM]
                                    )
                                    T.copy(
                                        v_ptr[0, bos_init + t, h_init + v_head_off, 0:HEAD_DIM], v_bf_0[t, 0:HEAD_DIM]
                                    )
                                    T.copy(raw_gate_ptr[0, bos_init + t, h_init, 0:HEAD_DIM], g_bf_0[t, 0:HEAD_DIM])
                        T.ascend_set_flag("MTE2_V", 0)
                        if BETA_BLOCK_COPY and qlen_init == window_size:
                            T.copy(
                                raw_beta_ptr[0, bos_init : bos_init + window_size, 0:num_heads],
                                beta_b_bf[:, 0:num_heads],
                            )
                        else:
                            _fill(beta_b_bf, 0)
                            T.ascend_set_flag("V_MTE2", 5)
                            T.ascend_wait_flag("V_MTE2", 5)
                            with T.SimtVF(threads=SIMT_THREADS):
                                for i in T.Parallel(window_size * num_heads):
                                    t, h = i // num_heads, i % num_heads
                                    beta_b_bf[t, h] = T.if_then_else(
                                        t < qlen_init,
                                        T.Cast("bfloat16", raw_beta_ptr[0, bos_init + t, h]),
                                        T.Cast("bfloat16", 0.0),
                                    )
                        T.ascend_set_flag("MTE2_V", 4)
                        s_meta[0] = b_init
                        s_meta[2] = T.int32(1)
                T.ascend_wait_flag("MTE2_V", 3)
                _exp(a_exp_all_ub, a_all_ub)
                T.ascend_set_flag("V_S", 0)
                T.ascend_wait_flag("V_S", 0)
                if use_replay:
                    T.copy(replay_rows_ptr[0:batch_size], replay_rows_ub[0:batch_size])
                    T.copy(replay_lens_ptr[0:batch_size], replay_lens_ub[0:batch_size])
                    # The Scalar reads these two buffers per task. A V-side wait
                    # does not stall the Scalar, so it could read the UB before
                    # the MTE2 copy landed and fold with a garbage record index.
                    T.ascend_set_flag("MTE2_V", 7)
                    T.ascend_set_flag("MTE2_S", 7)
                    T.ascend_wait_flag("MTE2_V", 7)
                    T.ascend_wait_flag("MTE2_S", 7)
                    # One MTE3->MTE2 flag per checkpoint stream buffer; all
                    # are primed once so the first task's loads never wait for
                    # a writeback that did not happen.
                    T.ascend_set_flag("MTE3_MTE2", 0)
                    T.ascend_set_flag("MTE3_MTE2", 1)
                    T.ascend_set_flag("MTE3_MTE2", 2)
                    T.ascend_set_flag("MTE3_MTE2", 3)
                    _fill(fold_zero, T.float32(0.0))
                # Ids 2/3 belong to the Cube-to-Vector projection barrier; the
                # Cube->Vector checkpoint tokens take 6.
                for step in T.serial(my_pairs + 1):
                    if step < my_pairs:
                        cur_slot = step % 2
                        cur_tid = 2 * (pair_start + step) + vector_id
                        cur_in_bounds = True if even_tasks else cur_tid < total_tasks
                        if use_replay:
                            # One Cube token per pair: the Cube's GM read of
                            # this pair's checkpoint has landed, so the fold's
                            # writeback below can never overwrite it. Consumed
                            # whether or not this task folds, so the counts
                            # stay matched for null pages and tail pairs.
                            T.ascend_cross_core_wait_flag(2, "PIPE_MTE3", 6)
                        if cur_in_bounds:
                            current_request = cur_tid // num_heads
                            current_head = cur_tid % num_heads
                            current_page = state_indices_ptr[current_request]
                            current_start = query_start_ptr[current_request]
                            current_length = query_start_ptr[current_request + 1] - current_start
                            if current_page > null_block_id:
                                s_args[0] = a_exp_all_ub[current_head]
                                if cur_slot == 0:
                                    T.ascend_wait_flag("MTE2_V", 0)
                                    T.ascend_wait_flag("MTE3_V", 0)
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_pack_records",
                                            T.access_ptr(k_bf_0, "rw"),
                                            T.access_ptr(k_out_bf, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE3", 0)
                                    _cast(q_f, q_bf_0, window_size * HEAD_DIM)
                                    _cast(k_f, k_bf_0, window_size * HEAD_DIM)
                                    T.ascend_wait_flag("S_V", 3)
                                    _cast(v_f_0, v_bf_0, window_size * HEAD_DIM)
                                    _cast(g_raw, g_bf_0, window_size * HEAD_DIM)
                                else:
                                    T.ascend_wait_flag("MTE2_V", 2)
                                    T.ascend_wait_flag("MTE3_V", 0)
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_pack_records",
                                            T.access_ptr(k_bf_1, "rw"),
                                            T.access_ptr(k_out_bf, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE3", 0)
                                    _cast(q_f, q_bf_1, window_size * HEAD_DIM)
                                    _cast(k_f, k_bf_1, window_size * HEAD_DIM)
                                    T.ascend_wait_flag("S_V", 4)
                                    _cast(v_f_1, v_bf_1, window_size * HEAD_DIM)
                                    _cast(g_raw, g_bf_1, window_size * HEAD_DIM)
                                T.ascend_wait_flag("V_MTE3", 0)
                                if current_length == window_size:
                                    T.copy(
                                        k_out_bf,
                                        key_gate_ptr[
                                            replay_rows_ub[current_request] if use_replay else current_request,
                                            current_head,
                                            0:window_size,
                                            0:HEAD_DIM,
                                        ],
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < current_length:
                                            T.copy(
                                                k_out_bf[t, 0:HEAD_DIM],
                                                key_gate_ptr[
                                                    replay_rows_ub[current_request] if use_replay else current_request,
                                                    current_head,
                                                    t,
                                                    0:HEAD_DIM,
                                                ],
                                            )
                                T.ascend_set_flag("MTE3_V", 0)
                        if step + 1 < my_pairs:
                            next_tid = cur_tid + 2
                            if even_tasks or next_tid < total_tasks:
                                next_request = next_tid // num_heads
                                next_head = next_tid % num_heads
                                next_page = state_indices_ptr[next_request]
                                if next_page > null_block_id:
                                    next_start = query_start_ptr[next_request]
                                    next_length = query_start_ptr[next_request + 1] - next_start
                                    if cur_slot == 0:
                                        T.ascend_wait_flag("V_MTE2", 2)
                                        T.copy(dt_bias_ptr[next_head : next_head + 1, 0:HEAD_DIM], dt_ub_1)
                                        if next_length == window_size:
                                            T.copy(
                                                q_ptr[0, next_start : next_start + window_size, next_head, 0:HEAD_DIM],
                                                q_bf_1,
                                            )
                                            T.copy(
                                                k_ptr[
                                                    0,
                                                    next_start : next_start + window_size,
                                                    next_head + k_head_off,
                                                    0:HEAD_DIM,
                                                ],
                                                k_bf_1,
                                            )
                                            T.copy(
                                                v_ptr[
                                                    0,
                                                    next_start : next_start + window_size,
                                                    next_head + v_head_off,
                                                    0:HEAD_DIM,
                                                ],
                                                v_bf_1,
                                            )
                                            T.copy(
                                                raw_gate_ptr[
                                                    0, next_start : next_start + window_size, next_head, 0:HEAD_DIM
                                                ],
                                                g_bf_1,
                                            )
                                        else:
                                            _fill(q_bf_1, 0)
                                            _fill(k_bf_1, 0)
                                            _fill(v_bf_1, 0)
                                            _fill(g_bf_1, 0)
                                            T.ascend_set_flag("V_MTE2", 5)
                                            T.ascend_wait_flag("V_MTE2", 5)
                                            for t in T.serial(window_size):
                                                if t < next_length:
                                                    T.copy(
                                                        q_ptr[0, next_start + t, next_head, 0:HEAD_DIM],
                                                        q_bf_1[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        k_ptr[0, next_start + t, next_head + k_head_off, 0:HEAD_DIM],
                                                        k_bf_1[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        v_ptr[0, next_start + t, next_head + v_head_off, 0:HEAD_DIM],
                                                        v_bf_1[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        raw_gate_ptr[0, next_start + t, next_head, 0:HEAD_DIM],
                                                        g_bf_1[t, 0:HEAD_DIM],
                                                    )
                                        T.ascend_set_flag("MTE2_V", 2)
                                    else:
                                        T.ascend_wait_flag("V_MTE2", 0)
                                        T.copy(dt_bias_ptr[next_head : next_head + 1, 0:HEAD_DIM], dt_ub_0)
                                        if next_length == window_size:
                                            T.copy(
                                                q_ptr[0, next_start : next_start + window_size, next_head, 0:HEAD_DIM],
                                                q_bf_0,
                                            )
                                            T.copy(
                                                k_ptr[
                                                    0,
                                                    next_start : next_start + window_size,
                                                    next_head + k_head_off,
                                                    0:HEAD_DIM,
                                                ],
                                                k_bf_0,
                                            )
                                            T.copy(
                                                v_ptr[
                                                    0,
                                                    next_start : next_start + window_size,
                                                    next_head + v_head_off,
                                                    0:HEAD_DIM,
                                                ],
                                                v_bf_0,
                                            )
                                            T.copy(
                                                raw_gate_ptr[
                                                    0, next_start : next_start + window_size, next_head, 0:HEAD_DIM
                                                ],
                                                g_bf_0,
                                            )
                                        else:
                                            _fill(q_bf_0, 0)
                                            _fill(k_bf_0, 0)
                                            _fill(v_bf_0, 0)
                                            _fill(g_bf_0, 0)
                                            T.ascend_set_flag("V_MTE2", 5)
                                            T.ascend_wait_flag("V_MTE2", 5)
                                            for t in T.serial(window_size):
                                                if t < next_length:
                                                    T.copy(
                                                        q_ptr[0, next_start + t, next_head, 0:HEAD_DIM],
                                                        q_bf_0[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        k_ptr[0, next_start + t, next_head + k_head_off, 0:HEAD_DIM],
                                                        k_bf_0[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        v_ptr[0, next_start + t, next_head + v_head_off, 0:HEAD_DIM],
                                                        v_bf_0[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        raw_gate_ptr[0, next_start + t, next_head, 0:HEAD_DIM],
                                                        g_bf_0[t, 0:HEAD_DIM],
                                                    )
                                        T.ascend_set_flag("MTE2_V", 0)
                        if cur_in_bounds:
                            current_request = cur_tid // num_heads
                            current_head = cur_tid % num_heads
                            current_page = state_indices_ptr[current_request]
                            current_start = query_start_ptr[current_request]
                            current_length = query_start_ptr[current_request + 1] - current_start
                            if use_replay:
                                # Defined in the block that consumes it: with an
                                # odd task count cur_in_bounds is a runtime
                                # expression, so each block gets its own TIR
                                # frame and a variable from the sibling block
                                # is outside its defining region.
                                fold_record = replay_rows_ub[current_request]
                                fold_len = T.min(replay_lens_ub[current_request], window_size)
                                has_replay = (fold_record >= 0) & (fold_len > 0) & (current_page > null_block_id)
                            if current_page > null_block_id:
                                T.ascend_wait_flag("MTE3_V", 1)
                                T.ascend_wait_flag("MTE3_V", 3)
                                if cur_slot == 0:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_preprocess",
                                            T.access_ptr(s_args, "rw"),
                                            T.access_ptr(q_f, "rw"),
                                            T.access_ptr(k_f, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(g_raw, "rw"),
                                            T.access_ptr(dt_ub_0, "rw"),
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(P_ub, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE2", 0)
                                else:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_preprocess",
                                            T.access_ptr(s_args, "rw"),
                                            T.access_ptr(q_f, "rw"),
                                            T.access_ptr(k_f, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(g_raw, "rw"),
                                            T.access_ptr(dt_ub_1, "rw"),
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(P_ub, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE2", 2)
                                if use_replay:
                                    if has_replay:
                                        # Scale the probes by the pending fold's total
                                        # decay and record its low-rank correction term,
                                        # so the Cube can GEMM the unfolded checkpoint.
                                        if cur_slot == 0:
                                            _push_task(
                                                P_ub,
                                                decay_ptr,
                                                normalized_key_ptr,
                                                correction_ptr,
                                                correction_fold_0,
                                                fold_record,
                                                current_head,
                                                decay_fold,
                                                normalized_key_fold,
                                                decay_fold_f32,
                                                key_fold_f32,
                                                push_D,
                                                push_scratch,
                                                t1_0,
                                                push_meta_0,
                                                fold_len,
                                            )
                                        else:
                                            _push_task(
                                                P_ub,
                                                decay_ptr,
                                                normalized_key_ptr,
                                                correction_ptr,
                                                correction_fold_1,
                                                fold_record,
                                                current_head,
                                                decay_fold,
                                                normalized_key_fold,
                                                decay_fold_f32,
                                                key_fold_f32,
                                                push_D,
                                                push_scratch,
                                                t1_1,
                                                push_meta_1,
                                                fold_len,
                                            )
                                T.ascend_set_flag("V_MTE3", 1)
                                T.ascend_wait_flag("V_MTE3", 1)
                                T.copy(
                                    P_ub,
                                    probe_workspace_ptr[cube_id * 2 + vector_id, cur_slot, 0:probe_rows, 0:HEAD_DIM],
                                )
                                T.ascend_set_flag("MTE3_V", 1)
                                if cur_slot == 0:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                                else:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                                # Publish converted BF16 records only after the VF has retired.
                                _cast(decay_bf, G_ub, window_size * HEAD_DIM)
                                T.ascend_set_flag("V_MTE3", 6)
                                T.ascend_wait_flag("V_MTE3", 6)
                                if current_length == window_size:
                                    T.copy(
                                        decay_bf,
                                        decay_ptr[
                                            replay_rows_ub[current_request] if use_replay else current_request,
                                            current_head,
                                            0:window_size,
                                            0:HEAD_DIM,
                                        ],
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < current_length:
                                            T.copy(
                                                decay_bf[t, 0:HEAD_DIM],
                                                decay_ptr[
                                                    replay_rows_ub[current_request] if use_replay else current_request,
                                                    current_head,
                                                    t,
                                                    0:HEAD_DIM,
                                                ],
                                            )
                                _cast(key_bf, k_hat, window_size * HEAD_DIM)
                                T.ascend_set_flag("V_MTE3", 6)
                                T.ascend_wait_flag("V_MTE3", 6)
                                if current_length == window_size:
                                    T.copy(
                                        key_bf,
                                        normalized_key_ptr[
                                            replay_rows_ub[current_request] if use_replay else current_request,
                                            current_head,
                                            0:window_size,
                                            0:HEAD_DIM,
                                        ],
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < current_length:
                                            T.copy(
                                                key_bf[t, 0:HEAD_DIM],
                                                normalized_key_ptr[
                                                    replay_rows_ub[current_request] if use_replay else current_request,
                                                    current_head,
                                                    t,
                                                    0:HEAD_DIM,
                                                ],
                                            )
                                T.ascend_set_flag("MTE3_V", 3)
                            else:
                                if cur_slot == 0:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                                else:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                                if s_meta[1] == T.int32(0):
                                    _fill(zero_bf, 0)
                                    T.ascend_set_flag("V_MTE3", 4)
                                    T.ascend_wait_flag("V_MTE3", 4)
                                    s_meta[1] = T.int32(1)
                                if current_length == window_size:
                                    T.copy(
                                        zero_bf,
                                        out_ptr[
                                            0, current_start : current_start + window_size, current_head, 0:HEAD_DIM
                                        ],
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < current_length:
                                            T.copy(
                                                zero_bf[t, 0:HEAD_DIM],
                                                out_ptr[0, current_start + t, current_head, 0:HEAD_DIM],
                                            )
                        elif cur_slot == 0:
                            T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                        else:
                            T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                    if step == 0:
                        if s_meta[2] == T.int32(1):
                            T.ascend_wait_flag("MTE2_V", 4)
                            _cast(beta_b_f, beta_b_bf, window_size * scalar_pitch)
                            _sigmoid(beta_b_sig, beta_b_f)
                    if step > 0:
                        prev_p = step - 1
                        prev_slot = prev_p % 2
                        prev_tid = 2 * (pair_start + prev_p) + vector_id
                        if prev_slot == 0:
                            T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 2)
                        else:
                            T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 3)
                        if even_tasks or prev_tid < total_tasks:
                            previous_request = prev_tid // num_heads
                            previous_head = prev_tid % num_heads
                            previous_page = state_indices_ptr[previous_request]
                            if previous_page > null_block_id:
                                previous_start = query_start_ptr[previous_request]
                                previous_length = query_start_ptr[previous_request + 1] - previous_start
                                previous_record = previous_request
                                if use_replay:
                                    previous_record = replay_rows_ub[previous_request]
                                T.ascend_wait_flag("V_MTE2", 1)
                                T.copy(
                                    projection_workspace_ptr[
                                        cube_id * 2 + vector_id, prev_slot, 0:probe_rows, 0:HEAD_DIM
                                    ],
                                    Y_ub,
                                )
                                T.ascend_set_flag("MTE2_V", 1)
                                T.ascend_wait_flag("MTE2_V", 1)
                                T.ascend_wait_flag("MTE3_V", 2)
                                if prev_slot == 0:
                                    T.ascend_wait_flag("V_S", 3)
                                else:
                                    T.ascend_wait_flag("V_S", 4)
                                if use_replay:
                                    # The Cube GEMMed the unfolded checkpoint with
                                    # decay-scaled probes; add the pushed-through
                                    # rank-len term before the solve. Both t1 and
                                    # the correction stay on the V pipe: the
                                    # previous iteration's push wrote them and the
                                    # V_MTE3 barrier above already drained it.
                                    prev_len = T.min(replay_lens_ub[previous_request], window_size)
                                    if (replay_rows_ub[previous_request] >= 0) & (prev_len > 0):
                                        if prev_slot == 0:
                                            T.evaluate(
                                                T.call_extern(
                                                    "handle",
                                                    "kda_apply_correction",
                                                    T.access_ptr(Y_ub, "rw"),
                                                    T.access_ptr(correction_fold_0, "rw"),
                                                    T.access_ptr(t1_0, "rw"),
                                                    T.access_ptr(fold_zero, "r"),
                                                    T.access_ptr(push_meta_0, "rw"),
                                                )
                                            )
                                        else:
                                            T.evaluate(
                                                T.call_extern(
                                                    "handle",
                                                    "kda_apply_correction",
                                                    T.access_ptr(Y_ub, "rw"),
                                                    T.access_ptr(correction_fold_1, "rw"),
                                                    T.access_ptr(t1_1, "rw"),
                                                    T.access_ptr(fold_zero, "r"),
                                                    T.access_ptr(push_meta_1, "rw"),
                                                )
                                            )
                                if s_meta[0] != previous_request:
                                    T.ascend_set_flag("V_MTE2", 4)
                                    T.ascend_wait_flag("V_MTE2", 4)
                                    if BETA_BLOCK_COPY and previous_length == window_size:
                                        T.copy(
                                            raw_beta_ptr[0, previous_start : previous_start + window_size, 0:num_heads],
                                            beta_b_bf[:, 0:num_heads],
                                        )
                                    else:
                                        _fill(beta_b_bf, 0)
                                        T.ascend_set_flag("V_MTE2", 5)
                                        T.ascend_wait_flag("V_MTE2", 5)
                                        with T.SimtVF(threads=SIMT_THREADS):
                                            for i in T.Parallel(window_size * num_heads):
                                                t, h = i // num_heads, i % num_heads
                                                beta_b_bf[t, h] = T.if_then_else(
                                                    t < previous_length,
                                                    T.Cast("bfloat16", raw_beta_ptr[0, previous_start + t, h]),
                                                    T.Cast("bfloat16", 0.0),
                                                )
                                    T.ascend_set_flag("MTE2_V", 4)
                                    T.ascend_wait_flag("MTE2_V", 4)
                                    _cast(beta_b_f, beta_b_bf, window_size * scalar_pitch)
                                    _sigmoid(beta_b_sig, beta_b_f)
                                    T.ascend_set_flag("V_S", 0)
                                    T.ascend_wait_flag("V_S", 0)
                                    s_meta[0] = previous_request
                                for t in T.serial(window_size):
                                    if t < previous_length:
                                        beta_cur[t] = beta_b_sig[t, previous_head]
                                    else:
                                        beta_cur[t] = T.float32(0.0)
                                if prev_slot == 0:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_solve",
                                            T.access_ptr(akk_0, "rw"),
                                            T.access_ptr(aqk_0, "rw"),
                                            T.access_ptr(diag_0, "rw"),
                                            T.access_ptr(beta_cur, "rw"),
                                            T.access_ptr(v_f_0, "rw"),
                                            T.access_ptr(Y_ub, "rw"),
                                            T.access_ptr(c_ub, "rw"),
                                            T.access_ptr(o_ub, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("S_V", 3)
                                else:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_solve",
                                            T.access_ptr(akk_1, "rw"),
                                            T.access_ptr(aqk_1, "rw"),
                                            T.access_ptr(diag_1, "rw"),
                                            T.access_ptr(beta_cur, "rw"),
                                            T.access_ptr(v_f_1, "rw"),
                                            T.access_ptr(Y_ub, "rw"),
                                            T.access_ptr(c_ub, "rw"),
                                            T.access_ptr(o_ub, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("S_V", 4)
                                T.ascend_set_flag("V_MTE2", 1)
                                T.ascend_set_flag("V_MTE3", 2)
                                _cast(o_bf, o_ub, window_size * HEAD_DIM)
                                T.ascend_set_flag("V_MTE3", 3)
                                T.ascend_wait_flag("V_MTE3", 2)
                                if previous_length == window_size:
                                    T.copy(
                                        c_ub, correction_ptr[previous_record, previous_head, 0:window_size, 0:HEAD_DIM]
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < previous_length:
                                            T.copy(
                                                c_ub[t, 0:HEAD_DIM],
                                                correction_ptr[previous_record, previous_head, t, 0:HEAD_DIM],
                                            )
                                T.ascend_wait_flag("V_MTE3", 3)
                                if previous_length == window_size:
                                    T.copy(
                                        o_bf,
                                        out_ptr[
                                            0, previous_start : previous_start + window_size, previous_head, 0:HEAD_DIM
                                        ],
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < previous_length:
                                            T.copy(
                                                o_bf[t, 0:HEAD_DIM],
                                                out_ptr[0, previous_start + t, previous_head, 0:HEAD_DIM],
                                            )
                                T.ascend_set_flag("MTE3_V", 2)
                    if step < my_pairs:
                        cur_slot_g = step % 2
                        cur_tid_g = 2 * (pair_start + step) + vector_id
                        if even_tasks or cur_tid_g < total_tasks:
                            if state_indices_ptr[cur_tid_g // num_heads] > null_block_id:
                                if cur_slot_g == 0:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_gram",
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(akk_0, "rw"),
                                            T.access_ptr(aqk_0, "rw"),
                                            T.access_ptr(diag_0, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_S", 3)
                                else:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_gram",
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(akk_1, "rw"),
                                            T.access_ptr(aqk_1, "rw"),
                                            T.access_ptr(diag_1, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_S", 4)
                            if use_replay:
                                # Recompute the task's fold parameters here:
                                # values assigned inside an earlier `if` region
                                # are immutable outside it.
                                fold_request_g = cur_tid_g // num_heads
                                fold_head_g = cur_tid_g % num_heads
                                fold_page_g = state_indices_ptr[fold_request_g]
                                fold_len_g = T.min(replay_lens_ub[fold_request_g], window_size)
                                has_replay_g = (
                                    (replay_rows_ub[fold_request_g] >= 0)
                                    & (fold_len_g > 0)
                                    & (fold_page_g > null_block_id)
                                )
                                if has_replay_g:
                                    # Issuing the loads before _push_task hangs
                                    # the kernel on 950DT, so they stay here.
                                    fold_state_row_g = fold_page_g * state_row_stride + fold_head_g * HEAD_DIM
                                    fold_case = step % 2
                                    if fold_case == 0:
                                        if cur_slot_g == 0:
                                            _fold_task(
                                                checkpoint_ptr,
                                                fold_state_row_g,
                                                state_fold_0,
                                                state_fold_1,
                                                0,
                                                1,
                                                correction_fold_0,
                                                fold_meta,
                                                push_D,
                                                key_fold_f32,
                                                fold_zero,
                                                fold_len_g,
                                            )
                                        else:
                                            _fold_task(
                                                checkpoint_ptr,
                                                fold_state_row_g,
                                                state_fold_0,
                                                state_fold_1,
                                                0,
                                                1,
                                                correction_fold_1,
                                                fold_meta,
                                                push_D,
                                                key_fold_f32,
                                                fold_zero,
                                                fold_len_g,
                                            )
                                    elif fold_case == 1:
                                        if cur_slot_g == 0:
                                            _fold_task(
                                                checkpoint_ptr,
                                                fold_state_row_g,
                                                state_fold_2,
                                                state_fold_3,
                                                2,
                                                3,
                                                correction_fold_0,
                                                fold_meta,
                                                push_D,
                                                key_fold_f32,
                                                fold_zero,
                                                fold_len_g,
                                            )
                                        else:
                                            _fold_task(
                                                checkpoint_ptr,
                                                fold_state_row_g,
                                                state_fold_2,
                                                state_fold_3,
                                                2,
                                                3,
                                                correction_fold_1,
                                                fold_meta,
                                                push_D,
                                                key_fold_f32,
                                                fold_zero,
                                                fold_len_g,
                                            )
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_wait_flag("V_MTE2", 2)
                T.ascend_wait_flag("V_MTE2", 1)
                T.ascend_wait_flag("MTE3_V", 0)
                T.ascend_wait_flag("MTE3_V", 1)
                T.ascend_wait_flag("MTE3_V", 2)
                T.ascend_wait_flag("MTE3_V", 3)
                T.ascend_wait_flag("S_V", 3)
                T.ascend_wait_flag("S_V", 4)

    return kda_recoverssm_verify_cube


# ---------------------------------------------------------------------------
# TileLang commit: fold accepted records into one layer.
#
# The TileLang counterpart of the Triton ``_commit_kda_state_kernel``
# non-aligned path, launched once per layer like the verify kernel: tensors
# are passed directly (no pointer tables), each block owns one
# (request, head) task, and the accepted window is folded in UB before the
# single writeback.
# ---------------------------------------------------------------------------

COMMIT_PLAN_ROWS = 3  # Accepted lens, final pages and record rows.
COMMIT_THREADS = 128
COMMIT_WARMUP_ELEMENTS = 16


@dataclass(frozen=True)
class CommitKey:
    """Static layout embedded in the generated commit program."""

    heads: int
    window: int
    capacity: int
    index_stride: int
    block_cap: int
    threads: int = COMMIT_THREADS


def _make_commit_jit() -> Any:
    """Build the per-layer commit kernel; the layout comes in through the key."""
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
        P: T.Tensor((COMMIT_PLAN_ROWS, capacity), "int32")  # type: ignore[no-redef]
        tasks = batch * heads
        with T.Kernel(block_cap) as block:  # noqa: SIM117 - preserve nested TileLang scopes
            state_ub = T.alloc_shared((HEAD_DIM, HEAD_DIM), "float32")
            correction_ub = T.alloc_shared((window, HEAD_DIM), "float32")
            key_ub = T.alloc_shared((window, HEAD_DIM), "bfloat16")
            decay_ub = T.alloc_shared((window, HEAD_DIM), "bfloat16")
            # One MTE3_MTE2 credit per AIV with a literal flag id: Ascend takes
            # the event id as an immediate, so a runtime slot index cannot
            # address the hardware flag. The wave loop pairs the credit
            # unconditionally at its top and bottom, so a guarded-out or tail
            # wave keeps the balance; the epilogue drains the last one.
            T.ascend_set_flag("MTE3_MTE2", 0)
            for wave in T.serial((tasks + block_cap - 1) // block_cap):
                task = wave * block_cap + block
                safe_task = T.min(task, T.max(tasks - 1, 0))
                row = safe_task // heads
                head = safe_task % heads
                count = P[0, row]
                src = PageIds[row]
                dst = P[1, row]
                record = P[2, row]
                T.ascend_wait_flag("MTE3_MTE2", 0)
                if (
                    task < tasks
                    and count > 0
                    and count <= window
                    and record >= 0
                    and record < capacity
                    and src > 0
                    and src < pages
                    and dst > 0
                    and dst < pages
                ):
                    state_row = src * row_stride + head * HEAD_DIM
                    T.copy(S[state_row : state_row + HEAD_DIM, 0:HEAD_DIM], state_ub)
                    T.copy(C[record, head, 0:count, 0:HEAD_DIM], correction_ub[0:count, 0:HEAD_DIM])
                    T.copy(K[record, head, 0:count, 0:HEAD_DIM], key_ub[0:count, 0:HEAD_DIM])
                    T.copy(D[record, head, 0:count, 0:HEAD_DIM], decay_ub[0:count, 0:HEAD_DIM])
                    T.ascend_set_flag("MTE2_V", 0)
                    T.ascend_wait_flag("MTE2_V", 0)
                    # S <- S * decay[pos] + correction[pos] outer key[pos],
                    # the Triton commit's forward recurrence over the accepted
                    # prefix. The T.Parallel fold needs its own SimtVF region,
                    # while the sync flags and DMA copies must stay outside it:
                    # a simt_vf function can only call simt_callee functions on
                    # Ascend.
                    for pos in T.serial(window):
                        if pos < count:
                            with T.SimtVF(threads=key.threads):
                                for i in T.Parallel(HEAD_DIM * HEAD_DIM):
                                    v = i // HEAD_DIM
                                    k = i % HEAD_DIM
                                    state_ub[v, k] = state_ub[v, k] * T.Cast(
                                        "float32", decay_ub[pos, k]
                                    ) + correction_ub[pos, v] * T.Cast("float32", key_ub[pos, k])
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    dst_row = dst * row_stride + head * HEAD_DIM
                    T.copy(state_ub, S[dst_row : dst_row + HEAD_DIM, 0:HEAD_DIM])
                T.ascend_set_flag("MTE3_MTE2", 0)
            T.ascend_wait_flag("MTE3_MTE2", 0)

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
            "state": make_tilelang_warmup_tensor(torch.float32, COMMIT_WARMUP_ELEMENTS * HEAD_DIM),
            "row_stride": HEAD_DIM,
            "correction": make_tilelang_warmup_tensor(torch.float32, records),
            "normalized_key": make_tilelang_warmup_tensor(torch.bfloat16, records),
            "decay": make_tilelang_warmup_tensor(torch.bfloat16, records),
            "page_ids": make_tilelang_warmup_tensor(torch.int32, COMMIT_WARMUP_ELEMENTS),
            "plan": make_tilelang_warmup_tensor(torch.int32, COMMIT_PLAN_ROWS, compile_key.capacity),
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
