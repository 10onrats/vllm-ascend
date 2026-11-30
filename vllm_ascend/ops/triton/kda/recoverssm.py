# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend RecoverSSM verify and batched accepted-state recovery.

Adapted from vLLM c4df37dfcc. Preserve its paged-cache strides and public
verify/commit contracts. Nonzero Q/K vectors are normalized to unit L2 norm.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.triton_utils import get_ub_size_bytes, get_vectorcore_num, init_device_properties_triton

# Conservative UB budgets in BV x BK FP32 matrix equivalents. Boundary recovery
# includes final/boundary accumulators and merge temporaries; these estimates
# are not compiler-reported live-buffer counts.
RECOVERSSM_COMMIT_UB_MATRICES = 2
RECOVERSSM_BOUNDARY_COMMIT_UB_MATRICES = 6
# Reserve tile rows for FP32 vectors and other temporary workspace.
RECOVERSSM_COMMIT_UB_HEADROOM_ROWS = 2
RECOVERSSM_VALUE_TILE = 64
RECOVERSSM_VALUE_TILE_LARGE = 128
RECOVERSSM_LARGE_TILE_MIN_PROGRAMS = 96
RECOVERSSM_CONV_TILE = 4096
RECOVERSSM_CONV_STRIDED_TILE = 256

# Replay tuning knobs for perf sweeps; all default to the tuned baseline.
# SMALL_TILE caps the value tile (BV=64) for every fused replay instead of only
# the aligned path. It doubles the program count but also doubles the K-side
# (q/k/gate/decay) loads per token; measured on a 56-vector-core 950DT it loses
# ~40% because the BV=128 grid already saturates the cores.
# NO_UNROLL keeps the replay's runtime loop bound instead of statically
# unrolling SPEC_QUERY_LEN steps.
# NUM_WARPS / NUM_STAGES override the fused-replay verify specialization's
# launch config (the plain verify keeps 4 / 2).
_RECOVERSSM_REPLAY_SMALL_TILE = os.environ.get("VLLM_ASCEND_KDA_REPLAY_SMALL_TILE", "0") == "1"
_RECOVERSSM_REPLAY_NO_UNROLL = os.environ.get("VLLM_ASCEND_KDA_REPLAY_NO_UNROLL", "0") == "1"
_RECOVERSSM_REPLAY_NUM_WARPS = int(os.environ.get("VLLM_ASCEND_KDA_REPLAY_NUM_WARPS", "4"))
_RECOVERSSM_REPLAY_NUM_STAGES = int(os.environ.get("VLLM_ASCEND_KDA_REPLAY_NUM_STAGES", "2"))
# PERSISTENT gives the fused-replay verify the commit kernel's schedule: one
# program per vector core strided-walks every (value tile, head, request) item,
# paying the launch prologue once per core instead of once per item. The
# plain (immediate) verify keeps the stock data-parallel grid either way.
_RECOVERSSM_REPLAY_PERSISTENT = os.environ.get("VLLM_ASCEND_KDA_REPLAY_PERSISTENT", "0") == "1"
# MATMUL_FOLD replaces the serial per-token rank-1 replay with one log-domain
# suffix scan plus a single tl.dot: three 2-D record loads instead of 3*len
# scattered loads, and the token fma chain moves to the cube units. It needs
# the fused replay's bfloat16 vector records, the non-aligned in-place plan,
# and dot-eligible tiles; anything else keeps the serial replay.
# The remaining knobs ablate the matmul form's primitives for perf triage:
# DOT_PREC=fast swaps the ieee fp32 dot for a native bf16 dot (diagnostic
# only - it re-rounds the fp32 corrections), BT raises the replay tile height
# and the dot's contraction to the chunk kernels' proven 64, and BLOCK_LOADS=1
# loads the records through make_block_ptr + tl.where like chunk_delta_h.
# ACC folds the decayed checkpoint into the dot's accumulator instead of a
# separate epilogue add, PROBE=nodot drops the dot to isolate its cost (the
# folded state is wrong - bench only), and SMALL_OUT caps the value tile at 64
# to halve the dot's [BV, BK] result.
# ROWS=1 replaces the dot with a commit_len-bounded rank-1 chain on the
# vector cores: the dot costs ~0.25 us of per-program overhead times every
# state tile regardless of its shape, so the cube path cannot pay for a
# one-dot fold. BT=0 (the default) keeps the dot's 16 floor or, for the rows
# form, just the spec window.
_RECOVERSSM_REPLAY_MATMUL_FOLD = os.environ.get("VLLM_ASCEND_KDA_REPLAY_MATMUL", "0") == "1"
_RECOVERSSM_REPLAY_MATMUL_DOT_IEEE = (
    os.environ.get("VLLM_ASCEND_KDA_REPLAY_MATMUL_DOT_PREC", "ieee") != "fast"
)
_RECOVERSSM_REPLAY_MATMUL_BT = int(os.environ.get("VLLM_ASCEND_KDA_REPLAY_MATMUL_BT", "0"))
_RECOVERSSM_REPLAY_MATMUL_BLOCK_LOADS = (
    os.environ.get("VLLM_ASCEND_KDA_REPLAY_MATMUL_BLOCK_LOADS", "0") == "1"
)
_RECOVERSSM_REPLAY_MATMUL_ACC = os.environ.get("VLLM_ASCEND_KDA_REPLAY_MATMUL_ACC", "0") == "1"
_RECOVERSSM_REPLAY_MATMUL_PROBE_NODOT = (
    os.environ.get("VLLM_ASCEND_KDA_REPLAY_MATMUL_PROBE", "") == "nodot"
)
_RECOVERSSM_REPLAY_MATMUL_SMALL_OUT = (
    os.environ.get("VLLM_ASCEND_KDA_REPLAY_MATMUL_SMALL_OUT", "0") == "1"
)
_RECOVERSSM_REPLAY_MATMUL_ROWS = os.environ.get("VLLM_ASCEND_KDA_REPLAY_MATMUL_ROWS", "0") == "1"


@triton.jit
def _kda_inverse_norm(norm_square):
    # Only rows with a nonzero norm are divided (aligned with FLA 26.10.0+feature).
    norm_square = tl.where(norm_square > 0.0, norm_square, 1.0)
    tl.static_assert(norm_square.dtype == tl.float32)
    return tl.rsqrt(norm_square)


@triton.jit
def _kda_l2_normalize(vector):
    return vector * _kda_inverse_norm(tl.sum(vector * vector))


@triton.jit
def _kda_gate(
    raw_g,
    dt_bias,
    A,
    lower_bound,
    USE_LOWER_BOUND: tl.constexpr,
):
    gate_input = raw_g + dt_bias
    if USE_LOWER_BOUND:
        scaled_gate = A * gate_input
        tl.static_assert(scaled_gate.dtype == tl.float32)
        return lower_bound * tl.sigmoid(scaled_gate)
    tl.static_assert(gate_input.dtype == tl.float32)
    softplus_input = 1.0 + tl.exp(gate_input)
    tl.static_assert(softplus_input.dtype == tl.float32)
    log_softplus = tl.log(softplus_input)
    softplus_gate = tl.where(
        gate_input > 20.0,
        gate_input,
        log_softplus,
    )
    return -A * softplus_gate


@triton.heuristics(
    {
        "HAS_RECORD_INDICES": lambda args: args["record_indices_ptr"] is not None,
        "HAS_REPLAY": lambda args: args["replay_commit_lens_ptr"] is not None,
    },
)
@triton.jit(do_not_specialize=["batch"])
def _kda_recoverssm_verify_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    raw_g_ptr,
    raw_beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_ptr,
    correction_cache_ptr,
    kg_cache_ptr,
    out_ptr,
    query_start_loc_ptr,
    state_indices_ptr,
    record_indices_ptr,
    replay_commit_lens_ptr,
    replay_final_state_indices_ptr,
    replay_boundary_state_indices_ptr,
    replay_boundary_recovery_lens_ptr,
    lower_bound,
    null_block_id,
    stride_q_token,
    stride_k_token,
    stride_v_token,
    stride_g_token,
    stride_beta_token,
    stride_state_block,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_correction_block,
    stride_correction_head,
    stride_correction_pos,
    stride_correction_dim,
    stride_kg_block,
    stride_kg_head,
    stride_kg_pos,
    stride_kg_dim,
    stride_out_token,
    stride_query_start_loc,
    stride_state_indices,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    HAS_RECORD_INDICES: tl.constexpr,
    HAS_REPLAY: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    UNROLL_REPLAY: tl.constexpr,
    MATMUL_FOLD: tl.constexpr,
    BT: tl.constexpr,
    DOT_IEEE: tl.constexpr,
    BLOCK_LOADS: tl.constexpr,
    ACC: tl.constexpr,
    PROBE_NODOT: tl.constexpr,
    ROWS: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    PERSISTENT: tl.constexpr,
    decay_cache_ptr=None,
    normalized_key_cache_ptr=None,
    STORE_RAW_GATE: tl.constexpr = True,
    batch=None,
):
    # PERSISTENT runs the fused replay on the commit kernel's schedule: one
    # program per vector core strided-walks every (value tile, head, request)
    # item, paying the launch prologue once per core instead of once per item.
    # The plain verify keeps the stock three-axis data-parallel grid.
    if PERSISTENT:
        program = tl.program_id(0)
        value_tiles = tl.cdiv(V, BV)
        step = tl.num_programs(0)
        count = tl.cdiv(batch * NUM_HEADS * value_tiles - program, step)
        for offset in range(count):
            pid = program + offset * step
            pid_v = pid % value_tiles
            rest = pid // value_tiles
            pid_h = rest % NUM_HEADS
            pid_b = rest // NUM_HEADS
            _verify_item(
                q_ptr,
                k_ptr,
                v_ptr,
                raw_g_ptr,
                raw_beta_ptr,
                A_log_ptr,
                dt_bias_ptr,
                state_ptr,
                correction_cache_ptr,
                kg_cache_ptr,
                out_ptr,
                query_start_loc_ptr,
                state_indices_ptr,
                record_indices_ptr,
                replay_commit_lens_ptr,
                replay_final_state_indices_ptr,
                replay_boundary_state_indices_ptr,
                replay_boundary_recovery_lens_ptr,
                lower_bound,
                null_block_id,
                stride_q_token,
                stride_k_token,
                stride_v_token,
                stride_g_token,
                stride_beta_token,
                stride_state_block,
                stride_state_head,
                stride_state_v,
                stride_state_k,
                stride_correction_block,
                stride_correction_head,
                stride_correction_pos,
                stride_correction_dim,
                stride_kg_block,
                stride_kg_head,
                stride_kg_pos,
                stride_kg_dim,
                stride_out_token,
                stride_query_start_loc,
                stride_state_indices,
                K,
                V,
                BK,
                BV,
                USE_LOWER_BOUND,
                HAS_RECORD_INDICES,
                HAS_REPLAY,
                ALIGN_MODE,
                SPEC_QUERY_LEN,
                UNROLL_REPLAY,
                MATMUL_FOLD,
                BT,
                DOT_IEEE,
                BLOCK_LOADS,
                ACC,
                PROBE_NODOT,
                ROWS,
                pid_v,
                pid_h,
                pid_b,
                NUM_HEADS,
                decay_cache_ptr=decay_cache_ptr,
                normalized_key_cache_ptr=normalized_key_cache_ptr,
                STORE_RAW_GATE=STORE_RAW_GATE,
            )
    else:
        _verify_item(
            q_ptr,
            k_ptr,
            v_ptr,
            raw_g_ptr,
            raw_beta_ptr,
            A_log_ptr,
            dt_bias_ptr,
            state_ptr,
            correction_cache_ptr,
            kg_cache_ptr,
            out_ptr,
            query_start_loc_ptr,
            state_indices_ptr,
            record_indices_ptr,
            replay_commit_lens_ptr,
            replay_final_state_indices_ptr,
            replay_boundary_state_indices_ptr,
            replay_boundary_recovery_lens_ptr,
            lower_bound,
            null_block_id,
            stride_q_token,
            stride_k_token,
            stride_v_token,
            stride_g_token,
            stride_beta_token,
            stride_state_block,
            stride_state_head,
            stride_state_v,
            stride_state_k,
            stride_correction_block,
            stride_correction_head,
            stride_correction_pos,
            stride_correction_dim,
            stride_kg_block,
            stride_kg_head,
            stride_kg_pos,
            stride_kg_dim,
            stride_out_token,
            stride_query_start_loc,
            stride_state_indices,
            K,
            V,
            BK,
            BV,
            USE_LOWER_BOUND,
            HAS_RECORD_INDICES,
            HAS_REPLAY,
            ALIGN_MODE,
            SPEC_QUERY_LEN,
            UNROLL_REPLAY,
            MATMUL_FOLD,
            BT,
            DOT_IEEE,
            BLOCK_LOADS,
            ACC,
            PROBE_NODOT,
            ROWS,
            tl.program_id(0),
            tl.program_id(1),
            tl.program_id(2),
            NUM_HEADS,
            decay_cache_ptr=decay_cache_ptr,
            normalized_key_cache_ptr=normalized_key_cache_ptr,
            STORE_RAW_GATE=STORE_RAW_GATE,
        )


@triton.jit
def _verify_item(
    q_ptr,
    k_ptr,
    v_ptr,
    raw_g_ptr,
    raw_beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_ptr,
    correction_cache_ptr,
    kg_cache_ptr,
    out_ptr,
    query_start_loc_ptr,
    state_indices_ptr,
    record_indices_ptr,
    replay_commit_lens_ptr,
    replay_final_state_indices_ptr,
    replay_boundary_state_indices_ptr,
    replay_boundary_recovery_lens_ptr,
    lower_bound,
    null_block_id,
    stride_q_token,
    stride_k_token,
    stride_v_token,
    stride_g_token,
    stride_beta_token,
    stride_state_block,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_correction_block,
    stride_correction_head,
    stride_correction_pos,
    stride_correction_dim,
    stride_kg_block,
    stride_kg_head,
    stride_kg_pos,
    stride_kg_dim,
    stride_out_token,
    stride_query_start_loc,
    stride_state_indices,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    HAS_RECORD_INDICES: tl.constexpr,
    HAS_REPLAY: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    UNROLL_REPLAY: tl.constexpr,
    MATMUL_FOLD: tl.constexpr,
    BT: tl.constexpr,
    DOT_IEEE: tl.constexpr,
    BLOCK_LOADS: tl.constexpr,
    ACC: tl.constexpr,
    PROBE_NODOT: tl.constexpr,
    ROWS: tl.constexpr,
    pid_v,
    pid_h,
    pid_b,
    NUM_HEADS: tl.constexpr,
    decay_cache_ptr=None,
    normalized_key_cache_ptr=None,
    STORE_RAW_GATE: tl.constexpr = True,
):
    # Advance a register-held checkpoint and record each token's compact
    # correction/key/gate; persistent checkpoint pages remain read-only.
    # In deferred RecoverSSM, records are indexed by record slot (from
    # record_indices) rather than by batch position, so a request's records
    # survive batch-order changes between steps.
    bos = tl.load(query_start_loc_ptr + pid_b * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_query_start_loc).to(tl.int64)
    query_len = eos - bos
    state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    # The record row for this request: its state index, or (deferred
    # RecoverSSM) its record slot from record_indices.
    record_row = state_idx
    if HAS_RECORD_INDICES:
        record_row = tl.load(record_indices_ptr + pid_b).to(tl.int64)
        # Ascend records have no scratch row: skip padding/capture rows (-1)
        # instead of writing past the last real request's record row.
        if record_row < 0:
            return

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    # Provably-full tiles (K a power of two, BV dividing V) drop their
    # predication masks entirely; ragged shapes keep the original masks.
    if K == BK:
        mask_k = None
    else:
        mask_k = offs_k < K
    if V % BV == 0:
        mask_v = None
    else:
        mask_v = offs_v < V
    if (K == BK) and (V % BV == 0):
        mask_state = None
    elif K == BK:
        mask_state = tl.broadcast_to((offs_v < V)[:, None], (BV, BK))
    elif V % BV == 0:
        mask_state = tl.broadcast_to((offs_k < K)[None, :], (BV, BK))
    else:
        mask_state = (offs_v < V)[:, None] & (offs_k < K)[None, :]

    if state_idx <= null_block_id:
        for token_offset in range(query_len):
            tl.store(
                out_ptr + (bos + token_offset) * stride_out_token + pid_h * V + offs_v,
                tl.zeros([BV], dtype=tl.float32),
                mask=mask_v,
            )
        return

    state_ptrs = (
        state_ptr
        + state_idx * stride_state_block
        + pid_h * stride_state_head
        + offs_v[:, None] * stride_state_v
        + offs_k[None, :] * stride_state_k
    )
    state = tl.load(state_ptrs, mask=mask_state, other=0.0 if mask_state is not None else None).to(tl.float32)
    a_log = tl.load(A_log_ptr + pid_h).to(tl.float32)
    tl.static_assert(a_log.dtype == tl.float32)
    A = tl.exp(a_log)

    # token_offset < query_len always holds inside range(query_len); the
    # token_valid masks and the tl.where state select are redundant and dropped.
    dt_bias = tl.load(
        dt_bias_ptr + pid_h * K + offs_k,
        mask=mask_k,
        other=0.0 if mask_k is not None else None,
    ).to(tl.float32)

    # Deferred RecoverSSM, fused path: fold the previous step's accepted
    # tokens into the checkpoint before this verify advances it.  The state is
    # already in registers, so the replay reuses this load instead of a
    # separate commit kernel's load + launch.  The load stays a single
    # top-level site: splitting it per branch makes the Ascend compiler
    # allocate a separate multi-buffered UB slot per site and overflow the
    # 248 KiB A5 budget.
    if HAS_REPLAY:
        commit_len = tl.load(replay_commit_lens_ptr + pid_b)
        if commit_len > 0:
            final_state_idx = tl.load(replay_final_state_indices_ptr + pid_b).to(tl.int64)
            boundary_state_idx = tl.load(replay_boundary_state_indices_ptr + pid_b).to(tl.int64)
            boundary_recovery_len = tl.load(replay_boundary_recovery_lens_ptr + pid_b)
            if final_state_idx > null_block_id:
                initial_state = state
                replay_correction_ptr = (
                    correction_cache_ptr
                    + record_row * stride_correction_block
                    + pid_h * stride_correction_head
                )
                replay_kg_ptr = (
                    kg_cache_ptr
                    + record_row * stride_kg_block
                    + pid_h * stride_kg_head
                )
                # The fused replay consumes the same cached decay and
                # normalized keys the commit kernel reads, so it skips the
                # per-token normalization and gate recomputation.
                replay_decay_ptr = None
                replay_normalized_key_ptr = None
                if decay_cache_ptr is not None:
                    replay_decay_ptr = decay_cache_ptr + (
                        (record_row * NUM_HEADS + pid_h) * SPEC_QUERY_LEN * K
                    )
                if normalized_key_cache_ptr is not None:
                    replay_normalized_key_ptr = normalized_key_cache_ptr + (
                        (record_row * NUM_HEADS + pid_h) * SPEC_QUERY_LEN * K
                    )
                final_decay = tl.full([BK], 1.0, tl.float32)
                final_correction = tl.zeros([BV, BK], tl.float32)
                if ALIGN_MODE:
                    boundary_decay = tl.full([BK], 1.0, tl.float32)
                    boundary_correction = tl.zeros([BV, BK], tl.float32)
                else:
                    # The non-aligned replay writes no boundary snapshot, so a
                    # full BV x BK placeholder would hold a whole UB matrix for
                    # a value that is only passed through.
                    boundary_decay = tl.full([1], 1.0, tl.float32)
                    boundary_correction = tl.zeros([1, 1], tl.float32)
                # VLLM_ASCEND_KDA_REPLAY_MATMUL=1 replaces the serial rank-1
                # replay with one log-domain suffix scan plus a single tl.dot:
                # three 2-D record loads instead of 3*len scattered loads, and
                # the fma chain moves off the vector cores. Padding rows of
                # the decay record load as 1.0 keep the suffix scan zero there
                # (log 1 == 0).
                if MATMUL_FOLD:
                    replay_len = tl.minimum(commit_len, SPEC_QUERY_LEN)
                    offs_t = tl.arange(0, BT)
                    row_valid = offs_t < replay_len
                    if mask_k is None:
                        record_mask = tl.broadcast_to(row_valid[:, None], (BT, BK))
                    else:
                        record_mask = row_valid[:, None] & mask_k[None, :]
                    if mask_v is None:
                        correction_mask = tl.broadcast_to(row_valid[:, None], (BT, BV))
                    else:
                        correction_mask = row_valid[:, None] & mask_v[None, :]
                    if BLOCK_LOADS:
                        p_decay = tl.make_block_ptr(
                            replay_decay_ptr, (SPEC_QUERY_LEN, K), (K, 1), (0, 0), (BT, BK), (1, 0)
                        )
                        decay_records = tl.where(
                            record_mask,
                            tl.load(p_decay, boundary_check=(0, 1)).to(tl.float32),
                            1.0,
                        )
                        p_key = tl.make_block_ptr(
                            replay_normalized_key_ptr, (SPEC_QUERY_LEN, K), (K, 1), (0, 0), (BT, BK), (1, 0)
                        )
                        normalized_keys = tl.where(
                            record_mask,
                            tl.load(p_key, boundary_check=(0, 1)).to(tl.float32),
                            0.0,
                        )
                        p_correction = tl.make_block_ptr(
                            replay_correction_ptr,
                            (SPEC_QUERY_LEN, V),
                            (stride_correction_pos, stride_correction_dim),
                            (0, pid_v * BV),
                            (BT, BV),
                            (1, 0),
                        )
                        corrections = tl.where(
                            correction_mask,
                            tl.load(p_correction, boundary_check=(0, 1)).to(tl.float32),
                            0.0,
                        )
                    else:
                        decay_records = tl.load(
                            replay_decay_ptr + offs_t[:, None] * K + offs_k[None, :],
                            mask=record_mask,
                            other=1.0,
                        ).to(tl.float32)
                        normalized_keys = tl.load(
                            replay_normalized_key_ptr + offs_t[:, None] * K + offs_k[None, :],
                            mask=record_mask,
                            other=0.0,
                        ).to(tl.float32)
                        corrections = tl.load(
                            replay_correction_ptr
                            + offs_t[:, None] * stride_correction_pos
                            + offs_v[None, :] * stride_correction_dim,
                            mask=correction_mask,
                            other=0.0,
                        ).to(tl.float32)
                    # The suffix decay product comes from a forward scan:
                    # exp(total - prefix[t]) is exactly exp(sum_{j>t} log d),
                    # and the padding rows (log 1 == 0) never disturb it.
                    log_decay = tl.log(decay_records)
                    prefix = tl.cumsum(log_decay, axis=0)
                    total = tl.sum(log_decay, axis=0)
                    weights = normalized_keys * tl.exp(total[None, :] - prefix)
                    final_decay = tl.exp(total)
                    if PROBE_NODOT:
                        # Bench-only probe: the poison sums keep the loads and
                        # the scan alive while the dot and its operand staging
                        # are removed; the folded state is missing the
                        # correction term.
                        poison = (tl.sum(corrections) + tl.sum(weights)) * 1e-30
                        final_correction = tl.zeros([BV, BK], dtype=tl.float32) + poison
                    elif ROWS:
                        # Vector-core correction sum: the dot's ~0.25 us
                        # per-program overhead dwarfs its compute, so the
                        # records stay on the loaded tiles and each accepted
                        # token adds one rank-1 update pulled out by row.
                        # The loop keeps a runtime bound like the serial
                        # replay's folded form: a static unroll multi-buffers
                        # every step's staging in UB and overflows the
                        # 248 KiB A5 budget. This is the rows form's fastest
                        # measured variant: hoisting tl.trans out of the loop
                        # and summing along axis 1 came back ~5x worse, so
                        # the axis-0 extraction stays.
                        final_correction = tl.zeros([BV, BK], tl.float32)
                        for t in range(0, replay_len):
                            c_t = tl.sum(
                                tl.where(offs_t[:, None] == t, corrections, 0.0), axis=0
                            )
                            w_t = tl.sum(
                                tl.where(offs_t[:, None] == t, weights, 0.0), axis=0
                            )
                            final_correction += c_t[:, None] * w_t[None, :]
                    elif ACC:
                        # The decayed checkpoint rides in the dot's accumulator;
                        # the epilogue stores the result without re-materializing
                        # a separate elementwise sum.
                        final_correction = tl.dot(
                            tl.trans(corrections),
                            weights,
                            acc=initial_state * final_decay[None, :],
                            input_precision="ieee",
                        )
                    elif DOT_IEEE:
                        final_correction = tl.dot(
                            tl.trans(corrections), weights, input_precision="ieee"
                        )
                    else:
                        # Diagnostic fast path: a native bf16 dot that
                        # re-rounds the fp32 corrections.
                        final_correction = tl.dot(
                            tl.trans(corrections).to(tl.bfloat16),
                            weights.to(tl.bfloat16),
                        )
                # The replay keeps a runtime bound to bound UB use and kernel
                # code size; the unrolled form is a trade of code footprint and
                # compile-time resource for a dropped dynamic loop bound.
                elif UNROLL_REPLAY:
                    for reverse_offset in tl.static_range(SPEC_QUERY_LEN):
                        if reverse_offset < commit_len:
                            final_decay, final_correction, boundary_decay, boundary_correction = _accumulate_kda_commit_step(
                                replay_correction_ptr,
                                replay_kg_ptr,
                                commit_len - reverse_offset - 1,
                                offs_k,
                                offs_v,
                                mask_k,
                                mask_v,
                                stride_correction_pos,
                                stride_correction_dim,
                                stride_kg_pos,
                                stride_kg_dim,
                                A,
                                dt_bias,
                                lower_bound,
                                boundary_recovery_len,
                                final_decay,
                                final_correction,
                                boundary_decay,
                                boundary_correction,
                                K,
                                USE_LOWER_BOUND,
                                ALIGN_MODE,
                                replay_decay_ptr,
                                replay_normalized_key_ptr,
                            )
                else:
                    for reverse_offset in range(0, tl.minimum(commit_len, SPEC_QUERY_LEN)):
                        final_decay, final_correction, boundary_decay, boundary_correction = _accumulate_kda_commit_step(
                            replay_correction_ptr,
                            replay_kg_ptr,
                            commit_len - reverse_offset - 1,
                            offs_k,
                            offs_v,
                            mask_k,
                            mask_v,
                            stride_correction_pos,
                            stride_correction_dim,
                            stride_kg_pos,
                            stride_kg_dim,
                            A,
                            dt_bias,
                            lower_bound,
                            boundary_recovery_len,
                            final_decay,
                            final_correction,
                            boundary_decay,
                            boundary_correction,
                            K,
                            USE_LOWER_BOUND,
                            ALIGN_MODE,
                            replay_decay_ptr,
                            replay_normalized_key_ptr,
                        )
                if ACC and not PROBE_NODOT and not ROWS:
                    # The accumulator form already folded the decayed
                    # checkpoint into the dot's result.
                    state = final_correction
                else:
                    state = initial_state * final_decay[None, :] + final_correction
                final_ptrs = (
                    state_ptr
                    + final_state_idx * stride_state_block
                    + pid_h * stride_state_head
                    + offs_v[:, None] * stride_state_v
                    + offs_k[None, :] * stride_state_k
                )
                tl.store(final_ptrs, state, mask=mask_state)
                if ALIGN_MODE:
                    # Only crossing requests have a boundary page; skip the
                    # dead materialization and store for the rest.
                    if boundary_state_idx > null_block_id:
                        boundary_ptrs = (
                            state_ptr
                            + boundary_state_idx * stride_state_block
                            + pid_h * stride_state_head
                            + offs_v[:, None] * stride_state_v
                            + offs_k[None, :] * stride_state_k
                        )
                        boundary_state = initial_state * boundary_decay[None, :] + boundary_correction
                        tl.store(boundary_ptrs, boundary_state, mask=mask_state)

    for token_offset in range(tl.maximum(query_len - 1, 0)):
        token = bos + token_offset
        q = tl.load(
            q_ptr + token * stride_q_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        k = tl.load(
            k_ptr + token * stride_k_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        v = tl.load(
            v_ptr + token * stride_v_token + pid_h * V + offs_v,
            mask=mask_v,
            other=0.0 if mask_v is not None else None,
        ).to(tl.float32)
        raw_g = tl.load(
            raw_g_ptr + token * stride_g_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        raw_beta = tl.load(
            raw_beta_ptr + token * stride_beta_token + pid_h,
        ).to(tl.float32)

        q = _kda_l2_normalize(q) * (K**-0.5)
        normalized_k = _kda_l2_normalize(k)
        gate = _kda_gate(raw_g, dt_bias, A, lower_bound, USE_LOWER_BOUND)
        tl.static_assert(gate.dtype == tl.float32)
        decay = tl.exp(gate)
        weighted_k = normalized_k * decay
        weighted_q = q * decay
        tl.static_assert(raw_beta.dtype == tl.float32)
        correction = (v - tl.sum(state * weighted_k[None, :], axis=1)) * tl.sigmoid(raw_beta)
        out = tl.sum(state * weighted_q[None, :], axis=1) + correction * tl.sum(normalized_k * q)
        state = state * decay[None, :] + correction[:, None] * normalized_k[None, :]
        tl.store(
            out_ptr + token * stride_out_token + pid_h * V + offs_v,
            out,
            mask=mask_v,
        )

        correction_ptr = (
            correction_cache_ptr
            + record_row * stride_correction_block
            + pid_h * stride_correction_head
            + token_offset * stride_correction_pos
        )
        tl.store(
            correction_ptr + offs_v * stride_correction_dim,
            correction,
            mask=mask_v,
        )
        if pid_v == 0:
            if decay_cache_ptr is not None:
                record = (
                    record_row * NUM_HEADS + pid_h
                ) * SPEC_QUERY_LEN + token_offset
                tl.store(decay_cache_ptr + record * K + offs_k, decay, mask=mask_k)
                if normalized_key_cache_ptr is not None:
                    tl.store(
                        normalized_key_cache_ptr + record * K + offs_k,
                        normalized_k,
                        mask=mask_k,
                    )
            kg_ptr = (
                kg_cache_ptr
                + record_row * stride_kg_block
                + pid_h * stride_kg_head
                + token_offset * stride_kg_pos
            )
            tl.store(
                kg_ptr + offs_k * stride_kg_dim,
                k,
                mask=mask_k,
            )
            if STORE_RAW_GATE:
                tl.store(
                    kg_ptr + (K + offs_k) * stride_kg_dim,
                    raw_g,
                    mask=mask_k,
                )
    if query_len > 0:
        token_offset = query_len - 1
        token = bos + token_offset
        q = tl.load(
            q_ptr + token * stride_q_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        k = tl.load(
            k_ptr + token * stride_k_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        v = tl.load(
            v_ptr + token * stride_v_token + pid_h * V + offs_v,
            mask=mask_v,
            other=0.0 if mask_v is not None else None,
        ).to(tl.float32)
        raw_g = tl.load(
            raw_g_ptr + token * stride_g_token + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        raw_beta = tl.load(
            raw_beta_ptr + token * stride_beta_token + pid_h,
        ).to(tl.float32)

        q = _kda_l2_normalize(q) * (K**-0.5)
        normalized_k = _kda_l2_normalize(k)
        gate = _kda_gate(raw_g, dt_bias, A, lower_bound, USE_LOWER_BOUND)
        tl.static_assert(gate.dtype == tl.float32)
        decay = tl.exp(gate)
        weighted_k = normalized_k * decay
        weighted_q = q * decay
        tl.static_assert(raw_beta.dtype == tl.float32)
        correction = (v - tl.sum(state * weighted_k[None, :], axis=1)) * tl.sigmoid(raw_beta)
        out = tl.sum(state * weighted_q[None, :], axis=1) + correction * tl.sum(normalized_k * q)
        tl.store(
            out_ptr + token * stride_out_token + pid_h * V + offs_v,
            out,
            mask=mask_v,
        )

        correction_ptr = (
            correction_cache_ptr
            + record_row * stride_correction_block
            + pid_h * stride_correction_head
            + token_offset * stride_correction_pos
        )
        tl.store(
            correction_ptr + offs_v * stride_correction_dim,
            correction,
            mask=mask_v,
        )
        if pid_v == 0:
            if decay_cache_ptr is not None:
                record = (
                    record_row * NUM_HEADS + pid_h
                ) * SPEC_QUERY_LEN + token_offset
                tl.store(decay_cache_ptr + record * K + offs_k, decay, mask=mask_k)
                if normalized_key_cache_ptr is not None:
                    tl.store(
                        normalized_key_cache_ptr + record * K + offs_k,
                        normalized_k,
                        mask=mask_k,
                    )
            kg_ptr = (
                kg_cache_ptr
                + record_row * stride_kg_block
                + pid_h * stride_kg_head
                + token_offset * stride_kg_pos
            )
            tl.store(
                kg_ptr + offs_k * stride_kg_dim,
                k,
                mask=mask_k,
            )
            if STORE_RAW_GATE:
                tl.store(
                    kg_ptr + (K + offs_k) * stride_kg_dim,
                    raw_g,
                    mask=mask_k,
                )


@triton.heuristics(
    {
        "HAS_REQUEST_INDICES": lambda args: args["request_indices_ptr"] is not None,
        "ALIGN_MODE": lambda args: args["block_table_ptr"] is not None,
    }
)
@triton.jit
def _prepare_commit_plan_kernel(
    num_accepted_ptr,
    request_indices_ptr,
    state_indices_ptr,
    query_start_loc_ptr,
    block_table_ptr,
    num_computed_ptr,
    commit_lens_ptr,
    state_commit_lens_ptr,
    boundary_commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    mamba_block_size,
    block_table_width,
    stride_num_accepted,
    stride_request_indices,
    stride_state_indices,
    stride_query_start_loc,
    stride_block_table_row,
    stride_block_table_col,
    stride_num_computed,
    SPEC_QUERY_LEN: tl.constexpr,
    HAS_REQUEST_INDICES: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
):
    spec_idx = tl.program_id(0)
    source_state_idx = tl.load(state_indices_ptr + spec_idx * stride_state_indices).to(tl.int64)
    request_idx = spec_idx
    if HAS_REQUEST_INDICES:
        request_idx = tl.load(request_indices_ptr + spec_idx * stride_request_indices).to(tl.int64)
    num_accepted = tl.load(num_accepted_ptr + request_idx * stride_num_accepted).to(tl.int32)
    bos = tl.load(query_start_loc_ptr + spec_idx * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (spec_idx + 1) * stride_query_start_loc).to(tl.int64)
    query_len = (eos - bos).to(tl.int32)
    commit_len = tl.minimum(tl.maximum(num_accepted, 0), query_len)
    commit_len = tl.minimum(commit_len, SPEC_QUERY_LEN)

    final_state_idx = source_state_idx
    boundary_state_idx = null_block_id
    boundary_recovery_len = 0
    if ALIGN_MODE:
        num_computed = tl.load(num_computed_ptr + request_idx * stride_num_computed).to(tl.int32)
        final_num_computed = num_computed + commit_len
        final_state_col = tl.minimum(final_num_computed // mamba_block_size, block_table_width - 1)
        final_state_idx = tl.load(
            block_table_ptr + request_idx * stride_block_table_row + final_state_col * stride_block_table_col
        ).to(tl.int64)
        next_boundary = (num_computed // mamba_block_size + 1) * mamba_block_size
        crosses_boundary = final_num_computed >= next_boundary
        boundary_recovery_len = next_boundary - num_computed
        boundary_state_idx = tl.load(
            block_table_ptr
            + request_idx * stride_block_table_row
            + (next_boundary // mamba_block_size - 1) * stride_block_table_col,
            mask=crosses_boundary,
            other=null_block_id,
        ).to(tl.int64)
    valid = (source_state_idx > null_block_id) & (commit_len > 0)
    tl.store(commit_lens_ptr + spec_idx, tl.where(valid, commit_len, 0))
    has_boundary = (boundary_state_idx > null_block_id) & (boundary_recovery_len > 0)
    # Predicate once per request, rather than reading several metadata arrays in
    # every head/value program merely to discover that it has no work.
    tl.store(state_commit_lens_ptr + spec_idx, tl.where(valid & ~has_boundary, commit_len, 0))
    tl.store(boundary_commit_lens_ptr + spec_idx, tl.where(valid & has_boundary, commit_len, 0))
    tl.store(
        final_state_indices_ptr + spec_idx,
        tl.where(valid, final_state_idx, null_block_id),
    )
    tl.store(
        boundary_state_indices_ptr + spec_idx,
        tl.where(valid, boundary_state_idx, null_block_id),
    )
    tl.store(
        boundary_recovery_lens_ptr + spec_idx,
        tl.where(valid, boundary_recovery_len, 0),
    )


@triton.jit
def _copy_conv_state_tile(
    source_ptr,
    final_ptr,
    boundary_ptr,
    channel_offsets,
    history_offsets,
    token_stride,
    commit_len,
    boundary_recovery_len,
    mask,
    boundary_valid,
    ALIGN_MODE: tl.constexpr,
):
    final_values = tl.load(
        source_ptr + channel_offsets + (commit_len - 1 + history_offsets) * token_stride,
        mask=mask,
    )
    if ALIGN_MODE:
        boundary_values = tl.load(
            source_ptr + channel_offsets + (boundary_recovery_len - 1 + history_offsets) * token_stride,
            mask=mask & boundary_valid,
        )
        tl.store(
            boundary_ptr + channel_offsets + history_offsets * token_stride,
            boundary_values,
            mask=mask & boundary_valid,
        )
    tl.store(
        final_ptr + channel_offsets + history_offsets * token_stride,
        final_values,
        mask=mask,
    )


@triton.jit
def _compact_conv_state_kernel(
    conv_state_ref_ptr,
    conv_state_base_addrs_ptr,
    conv_state_block_strides_ptr,
    conv_state_dim_strides_ptr,
    conv_state_token_strides_ptr,
    state_indices_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    conv_dim,
    conv_history_len,
    stride_state_indices,
    BLOCK_D: tl.constexpr,
    BLOCK_HISTORY: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    DIM_STRIDE: tl.constexpr = None,
    USE_1D_CHANNEL_GATHER: tl.constexpr = False,
):
    pid_d = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_l = tl.program_id(2)
    source_state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    if source_state_idx <= null_block_id:
        return

    commit_len = tl.load(commit_lens_ptr + pid_b)
    if commit_len == 0:
        return
    final_state_idx = tl.load(final_state_indices_ptr + pid_b).to(tl.int64)
    boundary_state_idx = tl.load(boundary_state_indices_ptr + pid_b).to(tl.int64)
    boundary_recovery_len = tl.load(boundary_recovery_lens_ptr + pid_b)

    if final_state_idx <= null_block_id:
        return

    base_addr = tl.load(conv_state_base_addrs_ptr + pid_l)
    block_stride = tl.load(conv_state_block_strides_ptr + pid_l)
    if DIM_STRIDE is None:
        dim_stride = tl.load(conv_state_dim_strides_ptr + pid_l)
    else:
        dim_stride = DIM_STRIDE
    token_stride = tl.load(conv_state_token_strides_ptr + pid_l)
    conv_state_ptr = base_addr.to(tl.pointer_type(conv_state_ref_ptr.dtype.element_ty))
    source_ptr = conv_state_ptr + source_state_idx * block_stride
    final_ptr = conv_state_ptr + final_state_idx * block_stride

    boundary_ptr = None
    if ALIGN_MODE:
        boundary_ptr = conv_state_ptr + boundary_state_idx * block_stride

    if USE_1D_CHANNEL_GATHER and (DIM_STRIDE is not None and DIM_STRIDE != 1):
        # A3 Triton 3.2 requires one-dimensional gathers for strided channels.
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        for history in tl.static_range(BLOCK_HISTORY):
            mask = (offs_d < conv_dim) & (history < conv_history_len)
            _copy_conv_state_tile(
                source_ptr,
                final_ptr,
                boundary_ptr,
                offs_d * dim_stride,
                history,
                token_stride,
                commit_len,
                boundary_recovery_len,
                mask,
                boundary_state_idx > null_block_id,
                ALIGN_MODE,
            )
        return
    offs_d = (pid_d * BLOCK_D + tl.arange(0, BLOCK_D))[None, :]
    offs_h = tl.arange(0, BLOCK_HISTORY)[:, None]
    mask = (offs_d < conv_dim) & (offs_h < conv_history_len)
    _copy_conv_state_tile(
        source_ptr,
        final_ptr,
        boundary_ptr,
        offs_d * dim_stride,
        offs_h,
        token_stride,
        commit_len,
        boundary_recovery_len,
        mask,
        boundary_state_idx > null_block_id,
        ALIGN_MODE,
    )


@triton.jit
def _accumulate_kda_commit_step(
    correction_cache_ptr,
    kg_cache_ptr,
    token_offset,
    offs_k,
    offs_v,
    mask_k,
    mask_v,
    stride_correction_cache_pos,
    stride_correction_cache_dim,
    stride_kg_cache_pos,
    stride_kg_cache_dim,
    A,
    dt_bias,
    lower_bound,
    boundary_recovery_len,
    final_decay,
    final_correction,
    boundary_decay,
    boundary_correction,
    K: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    decay_ptr=None,
    normalized_key_ptr=None,
):
    correction_ptr = correction_cache_ptr + token_offset * stride_correction_cache_pos
    kg_ptr = kg_cache_ptr + token_offset * stride_kg_cache_pos
    if normalized_key_ptr is None:
        k = tl.load(
            kg_ptr + offs_k * stride_kg_cache_dim,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
    else:
        normalized_k = tl.load(
            normalized_key_ptr + token_offset * K + offs_k, mask=mask_k, other=0.0 if mask_k is not None else None
        ).to(tl.float32)
    correction = tl.load(
        correction_ptr + offs_v * stride_correction_cache_dim,
        mask=mask_v,
        other=0.0 if mask_v is not None else None,
    ).to(tl.float32)
    if decay_ptr is None:
        raw_g = tl.load(
            kg_ptr + (K + offs_k) * stride_kg_cache_dim,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)
        gate = _kda_gate(
            raw_g,
            dt_bias,
            A,
            lower_bound,
            USE_LOWER_BOUND,
        )
        tl.static_assert(gate.dtype == tl.float32)
        decay = tl.exp(gate)
    else:
        decay = tl.load(
            decay_ptr + token_offset * K + offs_k, mask=mask_k, other=0.0 if mask_k is not None else None
        ).to(tl.float32)
    if normalized_key_ptr is None:
        normalized_k = _kda_l2_normalize(k)
    weighted_k = normalized_k * final_decay
    final_correction = tl.fma(correction[:, None], weighted_k[None, :], final_correction)
    final_decay *= decay
    if ALIGN_MODE:
        before_boundary = token_offset < boundary_recovery_len
        boundary_k = normalized_k * boundary_decay
        boundary_correction = tl.where(
            before_boundary,
            tl.fma(correction[:, None], boundary_k[None, :], boundary_correction),
            boundary_correction,
        )
        boundary_decay *= tl.where(before_boundary, decay, 1.0)
    return final_decay, final_correction, boundary_decay, boundary_correction


@triton.heuristics(
    {"HAS_RECORD_ROWS": lambda args: args["record_rows_ptr"] is not None},
)
@triton.jit(do_not_specialize=["num_layers", "batch"])
def _commit_kda_state_kernel(
    state_ref_ptr,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    correction_cache_ref_ptr,
    correction_cache_base_addrs_ptr,
    correction_cache_block_strides_ptr,
    kg_cache_ref_ptr,
    kg_cache_base_addrs_ptr,
    kg_cache_block_strides_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_indices_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    record_rows_ptr,
    lower_bound,
    null_block_id,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_correction_cache_head,
    stride_correction_cache_pos,
    stride_correction_cache_dim,
    stride_kg_cache_head,
    stride_kg_cache_pos,
    stride_kg_cache_dim,
    stride_A_layer,
    stride_A_head,
    stride_dt_bias_layer,
    stride_dt_bias_head,
    stride_dt_bias_dim,
    stride_state_indices,
    num_layers,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    HAS_RECORD_ROWS: tl.constexpr,
    batch=None,
    decay_base_addrs_ptr=None,
    normalized_key_base_addrs_ptr=None,
):
    program = tl.program_id(0)
    value_tiles = tl.cdiv(V, BV)
    tiles_per_request = num_layers * NUM_HEADS * value_tiles
    if batch is None:
        step = 1
        count = 1
    else:
        step = tl.num_programs(0)
        count = tl.cdiv(batch * tiles_per_request - program, step)
    for offset in range(count):
        # Spread each request's layers, heads and value tiles over the vector cores.
        pid = program + offset * step
        pid_v = pid % value_tiles
        pid_lh = pid // value_tiles
        request_layer = pid_lh // NUM_HEADS
        pid_b = request_layer // num_layers
        pid_l = request_layer % num_layers
        pid_h = pid_lh % NUM_HEADS

        commit_len = tl.load(commit_lens_ptr + pid_b)
        source_state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
        final_state_idx = tl.load(final_state_indices_ptr + pid_b).to(tl.int64)
        boundary_recovery_len = tl.load(boundary_recovery_lens_ptr + pid_b)
        boundary_state_idx = tl.load(boundary_state_indices_ptr + pid_b).to(tl.int64)
        if (commit_len > 0) & (source_state_idx > null_block_id) & (final_state_idx > null_block_id):
            # Deferred RecoverSSM reads the records from the request's record
            # slot (record_rows) instead of its state page index.
            record_row = source_state_idx
            if HAS_RECORD_ROWS:
                record_row = tl.load(record_rows_ptr + pid_b).to(tl.int64)
            state_base_addr = tl.load(state_base_addrs_ptr + pid_l)
            state_block_stride = tl.load(state_block_strides_ptr + pid_l)
            state_ptr = state_base_addr.to(tl.pointer_type(state_ref_ptr.dtype.element_ty))
            source_state_ptr = state_ptr + source_state_idx * state_block_stride + pid_h * stride_state_head

            correction_cache_base_addr = tl.load(correction_cache_base_addrs_ptr + pid_l)
            correction_cache_block_stride = tl.load(correction_cache_block_strides_ptr + pid_l)
            correction_cache_ptr = correction_cache_base_addr.to(
                tl.pointer_type(correction_cache_ref_ptr.dtype.element_ty)
            )
            correction_cache_ptr += record_row * correction_cache_block_stride + pid_h * stride_correction_cache_head
            kg_cache_base_addr = tl.load(kg_cache_base_addrs_ptr + pid_l)
            kg_cache_block_stride = tl.load(kg_cache_block_strides_ptr + pid_l)
            kg_cache_ptr = kg_cache_base_addr.to(tl.pointer_type(kg_cache_ref_ptr.dtype.element_ty))
            kg_cache_ptr += record_row * kg_cache_block_stride + pid_h * stride_kg_cache_head

            offs_k = tl.arange(0, BK)
            offs_v = pid_v * BV + tl.arange(0, BV)
            mask_k = None if K == BK else offs_k < K
            mask_v = None if V % BV == 0 else offs_v < V
            if K == BK and V % BV == 0:
                mask_state = None
            elif K == BK:
                mask_state = tl.broadcast_to((offs_v < V)[:, None], (BV, BK))
            elif V % BV == 0:
                mask_state = tl.broadcast_to((offs_k < K)[None, :], (BV, BK))
            else:
                mask_state = (offs_v < V)[:, None] & (offs_k < K)[None, :]
            state_ptrs = source_state_ptr + offs_v[:, None] * stride_state_v + offs_k[None, :] * stride_state_k
            if decay_base_addrs_ptr is None:
                a_log = tl.load(A_log_ptr + pid_l * stride_A_layer + pid_h * stride_A_head).to(tl.float32)
                tl.static_assert(a_log.dtype == tl.float32)
                A = tl.exp(a_log)

                dt_bias = tl.load(
                    dt_bias_ptr
                    + pid_l * stride_dt_bias_layer
                    + pid_h * stride_dt_bias_head
                    + offs_k * stride_dt_bias_dim,
                    mask=mask_k,
                    other=0.0 if mask_k is not None else None,
                ).to(tl.float32)
                decay_ptr = None
            else:
                base_addr = tl.load(decay_base_addrs_ptr + pid_l).to(tl.pointer_type(tl.bfloat16))
                decay_ptr = base_addr + (record_row * NUM_HEADS + pid_h) * SPEC_QUERY_LEN * K
                A = None
                dt_bias = None
            final_decay = tl.full([BK], 1.0, tl.float32)
            final_correction = tl.zeros([BV, BK], tl.float32)
            boundary_decay = tl.full([BK], 1.0, tl.float32)
            boundary_correction = tl.zeros([BV, BK], tl.float32)

            normalized_key_ptr = None
            if normalized_key_base_addrs_ptr is not None:
                key_base_addr = tl.load(normalized_key_base_addrs_ptr + pid_l).to(tl.pointer_type(tl.bfloat16))
                normalized_key_ptr = key_base_addr + (record_row * NUM_HEADS + pid_h) * SPEC_QUERY_LEN * K
            if batch is not None and not ALIGN_MODE:
                for reverse_offset in tl.static_range(SPEC_QUERY_LEN):
                    if reverse_offset < commit_len:
                        final_decay, final_correction, boundary_decay, boundary_correction = (
                            _accumulate_kda_commit_step(
                                correction_cache_ptr,
                                kg_cache_ptr,
                                commit_len - reverse_offset - 1,
                                offs_k,
                                offs_v,
                                mask_k,
                                mask_v,
                                stride_correction_cache_pos,
                                stride_correction_cache_dim,
                                stride_kg_cache_pos,
                                stride_kg_cache_dim,
                                A,
                                dt_bias,
                                lower_bound,
                                boundary_recovery_len,
                                final_decay,
                                final_correction,
                                boundary_decay,
                                boundary_correction,
                                K,
                                USE_LOWER_BOUND,
                                ALIGN_MODE,
                                decay_ptr,
                                normalized_key_ptr,
                            )
                        )
            else:
                for reverse_offset in range(commit_len):
                    final_decay, final_correction, boundary_decay, boundary_correction = _accumulate_kda_commit_step(
                        correction_cache_ptr,
                        kg_cache_ptr,
                        commit_len - reverse_offset - 1,
                        offs_k,
                        offs_v,
                        mask_k,
                        mask_v,
                        stride_correction_cache_pos,
                        stride_correction_cache_dim,
                        stride_kg_cache_pos,
                        stride_kg_cache_dim,
                        A,
                        dt_bias,
                        lower_bound,
                        boundary_recovery_len,
                        final_decay,
                        final_correction,
                        boundary_decay,
                        boundary_correction,
                        K,
                        USE_LOWER_BOUND,
                        ALIGN_MODE,
                        decay_ptr,
                        normalized_key_ptr,
                    )
            initial_state = tl.load(state_ptrs, mask=mask_state, other=0.0 if mask_state is not None else None).to(
                tl.float32
            )
            state = initial_state * final_decay[None, :] + final_correction
            if ALIGN_MODE:
                boundary_ptrs = (
                    state_ptr
                    + boundary_state_idx * state_block_stride
                    + pid_h * stride_state_head
                    + offs_v[:, None] * stride_state_v
                    + offs_k[None, :] * stride_state_k
                )
                boundary_state = initial_state * boundary_decay[None, :] + boundary_correction
                tl.store(
                    boundary_ptrs,
                    boundary_state,
                    mask=(boundary_state_idx > null_block_id)
                    if mask_state is None
                    else mask_state & (boundary_state_idx > null_block_id),
                )

            final_ptrs = (
                state_ptr
                + final_state_idx * state_block_stride
                + pid_h * stride_state_head
                + offs_v[:, None] * stride_state_v
                + offs_k[None, :] * stride_state_k
            )
            tl.store(final_ptrs, state, mask=mask_state)


def allocate_kda_decay_cache(key_gate: torch.Tensor) -> torch.Tensor | None:
    if not is_950():
        return None
    return torch.empty((*key_gate.shape[:-1], key_gate.size(-1) // 2), device=key_gate.device, dtype=torch.bfloat16)


def allocate_kda_verify_caches(key_gate: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    decay = allocate_kda_decay_cache(key_gate)
    return decay, torch.empty_like(decay) if decay is not None else None


def _validate_vector_cache(cache: torch.Tensor, shape: tuple[int, ...], device: torch.device) -> None:
    if cache.shape != shape or cache.dtype != torch.bfloat16 or cache.device != device or not cache.is_contiguous():
        raise ValueError(f"KDA RecoverSSM vector record needs contiguous BF16 shape {shape} on {device}")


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
    out: torch.Tensor | None = None,
    record_indices: torch.Tensor | None = None,
    replay_commit_lens: torch.Tensor | None = None,
    replay_final_state_indices: torch.Tensor | None = None,
    replay_boundary_state_indices: torch.Tensor | None = None,
    replay_boundary_recovery_lens: torch.Tensor | None = None,
    replay_align: bool = False,
    records_pool_size: int | None = None,
    decay_cache: torch.Tensor | None = None,
    normalized_key_cache: torch.Tensor | None = None,
    *,
    store_raw_gate: bool = True,
) -> torch.Tensor:
    """Verify a KDA speculative window.

    Request ``b`` writes its verify records to row ``b`` of the records, or to
    row ``record_indices[b]`` (deferred RecoverSSM: records indexed by request
    slot so they survive batch-order changes between steps).

    With ``replay_commit_lens`` (deferred RecoverSSM, fused path), the kernel
    first folds the previous step's accepted tokens into the checkpoint using
    the prepared flush plan, so no separate commit/flush kernel is needed.
    """
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError("KDA RecoverSSM q must have shape [1, tokens, heads, dim]")
    _, total_tokens, num_heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if k.shape != q.shape or v.shape != (1, total_tokens, num_heads, value_dim):
        raise ValueError("KDA RecoverSSM q, k, and v shapes are incompatible")
    if raw_g.shape != q.shape or raw_beta.shape != (1, total_tokens, num_heads):
        raise ValueError("KDA RecoverSSM gate or beta shape is incompatible")
    if any(tensor.stride()[2:] != (key_dim, 1) for tensor in (q, k, raw_g)):
        raise ValueError("KDA RecoverSSM q, k, and gate heads must be contiguous")
    if v.stride()[2:] != (value_dim, 1) or raw_beta.stride(2) != 1:
        raise ValueError("KDA RecoverSSM v and beta heads must be contiguous")
    num_blocks = checkpoint_state.shape[0]
    if checkpoint_state.shape[1:] != (
        num_heads,
        value_dim,
        key_dim,
    ):
        raise ValueError("KDA RecoverSSM checkpoint shape is incompatible")
    batch = state_indices.shape[0]
    record_blocks = num_blocks if records_pool_size is None else records_pool_size
    if record_blocks < batch:
        raise ValueError(
            f"KDA RecoverSSM records pool ({record_blocks}) is smaller than "
            f"the batch ({batch})"
        )
    record_capacity = record_blocks
    expected_correction_shape = (
        record_blocks,
        num_heads,
        spec_query_len,
        value_dim,
    )
    if correction_cache.shape != expected_correction_shape:
        raise ValueError(f"KDA RecoverSSM correction buffer needs shape {expected_correction_shape}")
    expected_kg_shape = (record_blocks, num_heads, spec_query_len, 2 * key_dim)
    if normalized_key_cache is not None:
        if decay_cache is None:
            raise ValueError("RecoverSSM normalized keys require the decay record")
        _validate_vector_cache(normalized_key_cache, (record_capacity, num_heads, spec_query_len, key_dim), q.device)
    if decay_cache is not None:
        _validate_vector_cache(decay_cache, (record_capacity, num_heads, spec_query_len, key_dim), q.device)
    if kg_cache.shape != expected_kg_shape:
        raise ValueError(f"KDA RecoverSSM key/gate buffer needs shape {expected_kg_shape}")
    if correction_cache.dtype != torch.float32:
        raise ValueError("KDA RecoverSSM correction buffer must use float32")
    if kg_cache.dtype != k.dtype:
        raise ValueError("KDA RecoverSSM key/gate buffer must match activation dtype")
    if A_log.shape != (num_heads,) or dt_bias.numel() != num_heads * key_dim:
        raise ValueError("KDA RecoverSSM gate parameters are incompatible")
    if not A_log.is_contiguous() or not dt_bias.is_contiguous():
        raise ValueError("KDA RecoverSSM gate parameters must be contiguous")
    if query_start_loc.shape[0] != batch + 1:
        raise ValueError("KDA RecoverSSM query metadata is incompatible")
    if total_tokens > batch * spec_query_len:
        raise ValueError("KDA RecoverSSM speculative decode input exceeds its activation capacity")
    if out is None:
        out = torch.empty_like(v)
    if out.shape != v.shape:
        raise ValueError("KDA RecoverSSM output shape is incompatible")
    if out.stride()[2:] != (value_dim, 1):
        raise ValueError("KDA RecoverSSM output heads must be contiguous")
    device = q.device
    if any(
        tensor.device != device
        for tensor in (
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            checkpoint_state,
            correction_cache,
            kg_cache,
            query_start_loc,
            state_indices,
            out,
        )
    ) or (record_indices is not None and record_indices.device != device):
        raise ValueError("KDA RecoverSSM inputs must be on the same device")
    replay_args = (
        replay_commit_lens,
        replay_final_state_indices,
        replay_boundary_state_indices,
        replay_boundary_recovery_lens,
    )
    if any(arg is not None for arg in replay_args):
        if any(arg is None for arg in replay_args):
            raise ValueError("KDA RecoverSSM replay plan is incomplete")
        if any(arg.device != device for arg in replay_args):
            raise ValueError("KDA RecoverSSM replay inputs must be on the same device")
        if record_indices is None:
            raise ValueError("KDA RecoverSSM replay requires record indices")
    if total_tokens == 0:
        return out

    block_k = triton.next_power_of_2(key_dim)
    # Grid specialization: large tiles halve redundant K-side loads and win once
    # enough programs keep the NPU busy; below that, smaller tiles keep more
    # programs in flight. Measured crossover: 96 programs (batch*heads*V tiles).
    # An aligned fused replay keeps the boundary-correction accumulator live
    # beside the checkpoint and the final accumulator, so it caps the value tile
    # instead of taking the large one; the plain and non-aligned fused paths stay
    # at the stock verify's matrix count and keep the large-tile upgrade.
    # VLLM_ASCEND_KDA_REPLAY_SMALL_TILE=1 extends that cap to every fused
    # replay, doubling the program count at the price of doubled K-side loads.
    is_a5 = is_950()
    block_v = min(triton.next_power_of_2(value_dim), RECOVERSSM_VALUE_TILE)
    has_replay = replay_commit_lens is not None
    caps_large_tile = has_replay and (replay_align or _RECOVERSSM_REPLAY_SMALL_TILE)
    if (
        is_a5
        and not caps_large_tile
        and block_v < RECOVERSSM_VALUE_TILE_LARGE
        and batch * num_heads >= RECOVERSSM_LARGE_TILE_MIN_PROGRAMS
    ):
        large_v = min(triton.next_power_of_2(value_dim), RECOVERSSM_VALUE_TILE_LARGE)
        if batch * num_heads * triton.cdiv(value_dim, large_v) >= RECOVERSSM_LARGE_TILE_MIN_PROGRAMS:
            block_v = large_v
    # The matmul fold needs the fused replay's bfloat16 vector records, the
    # non-aligned in-place plan, and dot-eligible tiles; the align variant
    # (no caller today) and ragged small shapes keep the serial replay.
    matmul_fold = (
        has_replay
        and _RECOVERSSM_REPLAY_MATMUL_FOLD
        and decay_cache is not None
        and normalized_key_cache is not None
        and not replay_align
        and block_k >= 16
        and block_v >= 16
    )
    # The ablation knobs stay off without the matmul fold so the plain verify
    # keeps its specialization key.
    dot_ieee = matmul_fold and _RECOVERSSM_REPLAY_MATMUL_DOT_IEEE
    block_loads = matmul_fold and _RECOVERSSM_REPLAY_MATMUL_BLOCK_LOADS
    matmul_acc = matmul_fold and _RECOVERSSM_REPLAY_MATMUL_ACC
    probe_nodot = matmul_fold and _RECOVERSSM_REPLAY_MATMUL_PROBE_NODOT
    rows_form = matmul_fold and _RECOVERSSM_REPLAY_MATMUL_ROWS
    if matmul_fold and _RECOVERSSM_REPLAY_MATMUL_SMALL_OUT:
        # Diagnostic: halve every [BV, BK] buffer the fold keeps alive to test
        # whether the large tile overflows the 248 KiB A5 UB and spills.
        block_v = min(block_v, RECOVERSSM_VALUE_TILE)
    block_t = triton.next_power_of_2(spec_query_len)
    if rows_form:
        # No dot to feed: the tile only needs to cover the spec window.
        block_t = max(2, block_t, _RECOVERSSM_REPLAY_MATMUL_BT)
    else:
        block_t = max(16, block_t, _RECOVERSSM_REPLAY_MATMUL_BT)
    persistent = is_a5 and _RECOVERSSM_REPLAY_PERSISTENT and has_replay
    if persistent:
        # The fused replay pays one launch prologue per vector core instead
        # of one per item; single-buffered staging keeps the A5 UB budget,
        # like the commit kernel's persistent launch.
        grid = (get_vectorcore_num(),)
        persistent_options = {"batch": batch}
        launch_num_stages = 1
    else:
        grid = (triton.cdiv(value_dim, block_v), num_heads, batch)
        persistent_options = {}
        launch_num_stages = _RECOVERSSM_REPLAY_NUM_STAGES if has_replay else 2
    _kda_recoverssm_verify_kernel[grid](
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        checkpoint_state,
        correction_cache,
        kg_cache,
        out,
        query_start_loc,
        state_indices,
        record_indices,
        replay_commit_lens,
        replay_final_state_indices,
        replay_boundary_state_indices,
        replay_boundary_recovery_lens,
        lower_bound or 0.0,
        NULL_BLOCK_ID,
        q.stride(1),
        k.stride(1),
        v.stride(1),
        raw_g.stride(1),
        raw_beta.stride(1),
        checkpoint_state.stride(0),
        checkpoint_state.stride(1),
        checkpoint_state.stride(2),
        checkpoint_state.stride(3),
        correction_cache.stride(0),
        correction_cache.stride(1),
        correction_cache.stride(2),
        correction_cache.stride(3),
        kg_cache.stride(0),
        kg_cache.stride(1),
        kg_cache.stride(2),
        kg_cache.stride(3),
        out.stride(1),
        query_start_loc.stride(0),
        state_indices.stride(0),
        K=key_dim,
        V=value_dim,
        BK=block_k,
        BV=block_v,
        USE_LOWER_BOUND=lower_bound is not None,
        ALIGN_MODE=replay_align,
        SPEC_QUERY_LEN=spec_query_len,
        # The replay's static expansion is a trade of kernel code footprint and
        # compile-time resource for a dropped dynamic loop bound. VLLM_ASCEND_
        # KDA_REPLAY_NO_UNROLL=1 keeps the runtime bound instead, as does the
        # persistent launch: the statically unrolled replay is too large for
        # the compiler to inline, which leaves an unsupported cross-function
        # pointer materialization in the MLIR pipeline.
        UNROLL_REPLAY=is_a5 and not persistent and not _RECOVERSSM_REPLAY_NO_UNROLL,
        MATMUL_FOLD=matmul_fold,
        BT=block_t,
        DOT_IEEE=dot_ieee,
        BLOCK_LOADS=block_loads,
        ACC=matmul_acc,
        PROBE_NODOT=probe_nodot,
        ROWS=rows_form,
        STORE_RAW_GATE=store_raw_gate or decay_cache is None or not is_a5,
        decay_cache_ptr=decay_cache,
        normalized_key_cache_ptr=normalized_key_cache,
        # The tuning knobs apply to the fused-replay specialization only; the
        # plain verify keeps its tuned defaults so the bench's immediate path
        # stays the control.
        num_warps=_RECOVERSSM_REPLAY_NUM_WARPS if has_replay else 4,
        num_stages=launch_num_stages,
        NUM_HEADS=num_heads,
        PERSISTENT=persistent,
        **persistent_options,
    )
    return out


def _conv_compaction_block_d(dim_stride):
    # A3 strided gathers need smaller tiles to fit the 192 KiB UB.
    return RECOVERSSM_CONV_TILE if is_950() or dim_stride == 1 else RECOVERSSM_CONV_STRIDED_TILE


@dataclass
class KDARecoverSSMCommitContext:
    conv_states: tuple[torch.Tensor, ...]
    conv_state_base_addrs: torch.Tensor
    conv_state_block_strides: torch.Tensor
    conv_state_dim_strides: torch.Tensor
    conv_state_token_strides: torch.Tensor
    conv_history_len: int
    checkpoints: tuple[torch.Tensor, ...]
    state_base_addrs: torch.Tensor
    state_block_strides: torch.Tensor
    correction_caches: tuple[torch.Tensor, ...]
    correction_cache_base_addrs: torch.Tensor
    correction_cache_block_strides: torch.Tensor
    decay_caches: tuple[torch.Tensor | None, ...]
    decay_base_addrs: torch.Tensor | None
    normalized_key_caches: tuple[torch.Tensor | None, ...]
    normalized_key_base_addrs: torch.Tensor | None
    kg_caches: tuple[torch.Tensor, ...]
    kg_cache_base_addrs: torch.Tensor
    kg_cache_block_strides: torch.Tensor
    commit_lens: torch.Tensor
    state_commit_lens: torch.Tensor
    boundary_commit_lens: torch.Tensor
    final_state_indices: torch.Tensor
    boundary_state_indices: torch.Tensor
    boundary_recovery_lens: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    lower_bound: float | None
    spec_query_len: int
    conv_dim_stride: int | None

    @classmethod
    def create(
        cls,
        layers: Sequence[Any],
        *,
        spec_query_len: int,
        max_num_reqs: int,
        backend: Literal["cute", "triton"] = "triton",
        records_pool_size: int | None = None,
    ) -> "KDARecoverSSMCommitContext":
        """Bind layer-owned page views and allocate reusable commit-plan buffers.

        ``backend`` is accepted for signature compatibility with the upstream
        factory on vLLM main, which selects between its CuTe and Triton commit
        kernels. Ascend only implements the Triton plan, so the value is
        ignored.

        ``records_pool_size`` relaxes the default same-pool layout: Ascend
        packs the correction/key-gate records into the state page pool, so by
        default the records' first dimension must equal the checkpoint's block
        count. Upstream vLLM keeps the records in a separate
        ``max_num_reqs``-sized pool; pass ``records_pool_size`` to reproduce
        that layout (records rows are then indexed by request slot, and the
        immediate path must keep every used state index below this size).
        """
        del backend
        if not layers:
            raise ValueError("KDA RecoverSSM commit requires at least one layer")
        if any(len(layer.kv_cache) not in (4, 6) for layer in layers):
            raise ValueError("KDA RecoverSSM pages must contain conv, state, correction, and key/gate")
        init_device_properties_triton()

        conv_states = [layer.kv_cache[0] for layer in layers]
        if not is_conv_state_dim_first():
            conv_states = [state.transpose(-1, -2) for state in conv_states]
        checkpoints = [layer.kv_cache[1] for layer in layers]
        correction_caches = [layer.kv_cache[2] for layer in layers]
        kg_caches = [layer.kv_cache[3] for layer in layers]
        # A5 pages append the bfloat16 decay and normalized-key vector records
        # the commit promotes to FP32 instead of recomputing the per-token gate.
        decay_caches = tuple(
            (layer.kv_cache[4] if len(layer.kv_cache) > 4 else None) for layer in layers
        )
        normalized_key_caches = tuple(
            (layer.kv_cache[5] if len(layer.kv_cache) > 5 else None) for layer in layers
        )
        A_log = [layer.A_log.reshape(-1) for layer in layers]
        dt_bias = [layer.dt_bias.view(layer.local_num_heads, layer.head_dim) for layer in layers]
        lower_bounds = {layer.gate_lower_bound for layer in layers}
        if len(lower_bounds) != 1:
            raise ValueError("KDA RecoverSSM layers need matching gate bounds")

        state_ref = checkpoints[0]
        if state_ref.ndim != 4:
            raise ValueError("KDA RecoverSSM checkpoint must be four-dimensional")
        num_blocks, num_heads, value_dim, key_dim = state_ref.shape
        for state in checkpoints:
            if (
                state.shape != state_ref.shape
                or state.dtype != state_ref.dtype
                or state.device != state_ref.device
                or state.stride()[1:] != state_ref.stride()[1:]
            ):
                raise ValueError("KDA RecoverSSM layers need matching checkpoint layout")
        record_blocks = num_blocks if records_pool_size is None else records_pool_size
        if record_blocks < max_num_reqs:
            raise ValueError(
                f"KDA RecoverSSM records pool ({record_blocks}) is smaller than "
                f"max_num_reqs ({max_num_reqs})"
            )
        record_capacity = record_blocks
        correction_ref = correction_caches[0]
        expected_correction_shape = (
            record_blocks,
            num_heads,
            spec_query_len,
            value_dim,
        )
        for correction_cache in correction_caches:
            if (
                correction_cache.shape != expected_correction_shape
                or correction_cache.dtype != torch.float32
                or correction_cache.device != state_ref.device
                or correction_cache.stride()[1:] != correction_ref.stride()[1:]
            ):
                raise ValueError(f"KDA RecoverSSM correction buffers need float32 shape {expected_correction_shape}")
        expected_kg_shape = (record_blocks, num_heads, spec_query_len, 2 * key_dim)
        kg_ref = kg_caches[0]
        for kg_cache in kg_caches:
            if (
                kg_cache.shape != expected_kg_shape
                or kg_cache.dtype != kg_ref.dtype
                or kg_cache.device != state_ref.device
                or kg_cache.stride()[1:] != kg_ref.stride()[1:]
            ):
                raise ValueError(f"KDA RecoverSSM key/gate buffers need shape {expected_kg_shape}")
        if any(param.shape != (num_heads,) for param in A_log):
            raise ValueError("KDA RecoverSSM A_log shape is incompatible")
        if any(param.shape != (num_heads, key_dim) for param in dt_bias):
            raise ValueError("KDA RecoverSSM dt_bias shape is incompatible")

        conv_ref = conv_states[0]
        if conv_ref.ndim != 3:
            raise ValueError("KDA RecoverSSM conv state must be three-dimensional")
        conv_dim, conv_state_len = conv_ref.shape[1:]
        conv_history_len = conv_state_len - spec_query_len + 1
        if conv_history_len <= 0:
            raise ValueError("KDA RecoverSSM conv state is shorter than its window")
        for conv_state in conv_states:
            if (
                conv_state.shape != conv_ref.shape
                or conv_state.dtype != conv_ref.dtype
                or conv_state.device != state_ref.device
                or conv_state.shape[0] != num_blocks
            ):
                raise ValueError("KDA RecoverSSM layers need matching conv state")

        device = state_ref.device

        def _base_addrs(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
            return torch.tensor(
                [tensor.data_ptr() for tensor in tensors],
                dtype=torch.int64,
                device=device,
            )

        def _block_strides(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
            return torch.tensor(
                [tensor.stride(0) for tensor in tensors],
                dtype=torch.int64,
                device=device,
            )

        if any(key is not None and decay is None for key, decay in zip(normalized_key_caches, decay_caches)):
            raise ValueError("RecoverSSM normalized keys require the decay record")

        def vector_record_addrs(caches: Sequence[torch.Tensor | None]) -> torch.Tensor | None:
            present = [cache for cache in caches if cache is not None]
            for cache in present:
                _validate_vector_cache(cache, (record_capacity, num_heads, spec_query_len, key_dim), device)
            return _base_addrs(present) if len(present) == len(layers) else None

        return cls(
            decay_caches=decay_caches,
            decay_base_addrs=vector_record_addrs(decay_caches),
            normalized_key_caches=normalized_key_caches,
            normalized_key_base_addrs=vector_record_addrs(normalized_key_caches),
            conv_states=tuple(conv_states),
            conv_state_base_addrs=_base_addrs(conv_states),
            conv_state_block_strides=_block_strides(conv_states),
            conv_state_dim_strides=torch.tensor(
                [state.stride(1) for state in conv_states],
                dtype=torch.int64,
                device=device,
            ),
            conv_state_token_strides=torch.tensor(
                [state.stride(2) for state in conv_states],
                dtype=torch.int64,
                device=device,
            ),
            conv_history_len=conv_history_len,
            checkpoints=tuple(checkpoints),
            state_base_addrs=_base_addrs(checkpoints),
            state_block_strides=_block_strides(checkpoints),
            correction_caches=tuple(correction_caches),
            correction_cache_base_addrs=_base_addrs(correction_caches),
            correction_cache_block_strides=_block_strides(correction_caches),
            kg_caches=tuple(kg_caches),
            kg_cache_base_addrs=_base_addrs(kg_caches),
            kg_cache_block_strides=_block_strides(kg_caches),
            commit_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            state_commit_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            boundary_commit_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            final_state_indices=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            boundary_state_indices=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            boundary_recovery_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            A_log=torch.stack(tuple(A_log)).contiguous(),
            dt_bias=torch.stack(tuple(dt_bias)).contiguous(),
            lower_bound=lower_bounds.pop(),
            spec_query_len=spec_query_len,
            conv_dim_stride=(
                conv_ref.stride(1) if all(state.stride(1) == conv_ref.stride(1) for state in conv_states) else None
            ),
        )

    def commit(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_indices: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
        mamba_block_size: int | None = None,
        record_rows: torch.Tensor | None = None,
        pending: torch.Tensor | None = None,
        eager: torch.Tensor | None = None,
    ) -> None:
        """Fold accepted KDA and convolution inputs into every layer.

        Deferred RecoverSSM (``pending``, ``record_rows``): the records of
        request b are in slot ``record_rows[b]``; its accepted count becomes
        that slot's pending replay (the next verify folds it in), except for
        the rows of ``eager`` (a [B] mask, or None: no row), which are
        committed now.
        """
        batch = state_indices.shape[0]
        if batch == 0:
            return
        if batch > self.commit_lens.shape[0]:
            raise ValueError("KDA RecoverSSM commit batch exceeds its plan capacity")
        if query_start_loc.shape[0] != batch + 1:
            raise ValueError("KDA RecoverSSM commit metadata is incompatible")
        if request_indices is not None and request_indices.shape[0] < batch:
            raise ValueError("KDA RecoverSSM request mapping is too short")
        align_args = (block_table, num_computed_tokens, mamba_block_size)
        if any(arg is not None for arg in align_args) and any(arg is None for arg in align_args):
            raise ValueError("KDA RecoverSSM align metadata is incomplete")
        if mamba_block_size is not None and mamba_block_size < self.spec_query_len:
            raise ValueError("KDA RecoverSSM align block size must cover one speculative window")
        if block_table is not None and block_table.ndim != 2:
            raise ValueError("KDA RecoverSSM block table must be two-dimensional")
        device = self.checkpoints[0].device
        if (
            any(
                tensor.device != device
                for tensor in (
                    num_accepted_tokens,
                    state_indices,
                    query_start_loc,
                )
            )
            or (request_indices is not None and request_indices.device != device)
            or (block_table is not None and block_table.device != device)
            or (num_computed_tokens is not None and num_computed_tokens.device != device)
            or (record_rows is not None and record_rows.device != device)
            or (pending is not None and pending.device != device)
            or (eager is not None and eager.device != device)
        ):
            raise ValueError("KDA RecoverSSM commit inputs must be on the same device")

        block_table_stride = (0, 0) if block_table is None else block_table.stride()
        num_computed_stride = 0 if num_computed_tokens is None else num_computed_tokens.stride(0)

        _prepare_commit_plan_kernel[(batch,)](
            num_accepted_tokens,
            request_indices,
            state_indices,
            query_start_loc,
            block_table,
            num_computed_tokens,
            self.commit_lens,
            self.state_commit_lens,
            self.boundary_commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            NULL_BLOCK_ID,
            mamba_block_size or 1,
            block_table.shape[1] if block_table is not None else 1,
            num_accepted_tokens.stride(0),
            request_indices.stride(0) if request_indices is not None else 0,
            state_indices.stride(0),
            query_start_loc.stride(0),
            block_table_stride[0],
            block_table_stride[1],
            num_computed_stride,
            SPEC_QUERY_LEN=self.spec_query_len,
            num_warps=1,
        )
        if pending is not None:
            assert record_rows is not None
            _defer_commit_kernel[(batch,)](
                state_indices,
                self.commit_lens,
                self.state_commit_lens,
                self.boundary_commit_lens,
                record_rows,
                pending,
                eager,
                NULL_BLOCK_ID,
                state_indices.stride(0),
                num_warps=1,
            )
            if eager is None:
                return
        self._fold(state_indices, batch, block_table is not None, record_rows)

    def prepare_flush(
        self,
        state_indices: torch.Tensor,
        record_rows: torch.Tensor,
        pending: torch.Tensor,
    ) -> int:
        """Build the step's flush plan (``commit_lens`` and the per-row
        destination indices) once, for the fold kernels and the fused replay."""
        batch = state_indices.shape[0]
        if batch == 0:
            return 0
        if batch > self.commit_lens.shape[0]:
            raise ValueError("KDA RecoverSSM flush batch exceeds its plan capacity")
        _prepare_flush_plan_kernel[(batch,)](
            state_indices,
            record_rows,
            pending,
            self.commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            NULL_BLOCK_ID,
            state_indices.stride(0),
            SPEC_QUERY_LEN=self.spec_query_len,
            num_warps=1,
        )
        self._flush_state_indices = state_indices
        self._flush_record_rows = record_rows
        self._flush_batch = batch
        return batch

    def flush(
        self,
        state_indices: torch.Tensor,
        record_rows: torch.Tensor,
        pending: torch.Tensor,
    ) -> None:
        """Deferred RecoverSSM: fold the pending replays of the step's requests
        (``record_rows[b]``: request b's record slot) into their checkpoints in
        place, every layer, so a verify that does not replay them starts from
        the accepted state. ``pending`` is left: the commit after this step's
        sampling rewrites it."""
        if self.prepare_flush(state_indices, record_rows, pending) == 0:
            return
        self._fold(state_indices, self._flush_batch, False, record_rows)

    def compact_conv(
        self,
        state_indices: torch.Tensor,
        record_rows: torch.Tensor,
        pending: torch.Tensor,
    ) -> None:
        """Prepare the replay plan and compact the conv history only.

        The fused verify folds the recurrent state replay itself, so the
        deferred step only needs the conv history shifted before the conv.
        """
        if self.prepare_flush(state_indices, record_rows, pending) == 0:
            return
        self._compact_conv(state_indices, self._flush_batch, False)

    def _fold(
        self,
        state_indices: torch.Tensor,
        batch: int,
        align: bool,
        record_rows: torch.Tensor | None = None,
    ) -> None:
        """Run a prepared plan: the conv state compaction and the state commit."""
        self._compact_conv(state_indices, batch, align)
        self._commit_state(state_indices, batch, align, record_rows)

    def _compact_conv(
        self,
        state_indices: torch.Tensor,
        batch: int,
        align: bool,
    ) -> None:
        """Compact the conv history of the plan's requests."""
        fold_layers = len(self.checkpoints)
        conv_ref = self.conv_states[0]
        conv_dim = conv_ref.shape[1]
        block_history = triton.next_power_of_2(self.conv_history_len)
        conv_block_d = _conv_compaction_block_d(self.conv_dim_stride)
        _compact_conv_state_kernel[(triton.cdiv(conv_dim, conv_block_d), batch, fold_layers)](
            conv_ref,
            self.conv_state_base_addrs,
            self.conv_state_block_strides,
            self.conv_state_dim_strides,
            self.conv_state_token_strides,
            state_indices,
            self.commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            NULL_BLOCK_ID,
            conv_dim,
            self.conv_history_len,
            state_indices.stride(0),
            BLOCK_D=conv_block_d,
            BLOCK_HISTORY=block_history,
            ALIGN_MODE=align,
            DIM_STRIDE=self.conv_dim_stride,
            USE_1D_CHANNEL_GATHER=not is_950(),
            num_warps=4,
        )

    def _commit_state(
        self,
        state_indices: torch.Tensor,
        batch: int,
        align: bool,
        record_rows: torch.Tensor | None,
    ) -> None:
        """Fold the plan's accepted records into the recurrent checkpoints."""
        fold_layers = len(self.checkpoints)
        state_ref = self.checkpoints[0]
        correction_ref = self.correction_caches[0]
        assert correction_ref.dtype == torch.float32
        _, num_heads, value_dim, key_dim = state_ref.shape
        block_k = triton.next_power_of_2(key_dim)
        matrix_element_size = correction_ref.element_size()
        is_a5 = is_950()
        # Most aligned decode steps do not cross a cache-block boundary. Recover
        # them without boundary matrices; only crossing requests use the full path.
        # Both kernels select requests on-device, without synchronizing graph replay.
        value_tile = RECOVERSSM_VALUE_TILE * 2 if is_a5 else RECOVERSSM_VALUE_TILE
        bytes_per_row = RECOVERSSM_COMMIT_UB_MATRICES * block_k * matrix_element_size
        max_rows = max(1, get_ub_size_bytes() // bytes_per_row - RECOVERSSM_COMMIT_UB_HEADROOM_ROWS)
        value_tile = min(value_tile, 1 << (max_rows.bit_length() - 1))
        block_v = min(triton.next_power_of_2(value_dim), value_tile)
        grid = (triton.cdiv(value_dim, block_v) * fold_layers * num_heads * batch,)
        commit_prefix_args = (
            state_ref,
            self.state_base_addrs,
            self.state_block_strides,
            correction_ref,
            self.correction_cache_base_addrs,
            self.correction_cache_block_strides,
            self.kg_caches[0],
            self.kg_cache_base_addrs,
            self.kg_cache_block_strides,
            self.A_log,
            self.dt_bias,
            state_indices,
        )
        commit_suffix_args = (
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            record_rows,
            self.lower_bound or 0.0,
            NULL_BLOCK_ID,
            state_ref.stride(1),
            state_ref.stride(2),
            state_ref.stride(3),
            correction_ref.stride(1),
            correction_ref.stride(2),
            correction_ref.stride(3),
            self.kg_caches[0].stride(1),
            self.kg_caches[0].stride(2),
            self.kg_caches[0].stride(3),
            self.A_log.stride(0),
            self.A_log.stride(1),
            self.dt_bias.stride(0),
            self.dt_bias.stride(1),
            self.dt_bias.stride(2),
            state_indices.stride(0),
            fold_layers,
        )
        commit_meta = dict(
            K=key_dim,
            V=value_dim,
            BK=block_k,
            BV=block_v,
            NUM_HEADS=num_heads,
            USE_LOWER_BOUND=self.lower_bound is not None,
            decay_base_addrs_ptr=self.decay_base_addrs,
            normalized_key_base_addrs_ptr=self.normalized_key_base_addrs,
            SPEC_QUERY_LEN=self.spec_query_len,
            num_warps=4,
            num_stages=2,
        )
        ordinary_options = {}
        ordinary_meta = commit_meta
        if is_a5:
            grid = (get_vectorcore_num(),)
            ordinary_options = {"batch": batch}
            ordinary_meta = {**commit_meta, "num_stages": 1}
        _commit_kda_state_kernel[grid](
            *commit_prefix_args,
            self.state_commit_lens if align else self.commit_lens,
            *commit_suffix_args,
            **ordinary_meta,
            ALIGN_MODE=False,
            **ordinary_options,
        )
        if align:
            # Boundary snapshots need six matrices per head.
            bytes_per_row = RECOVERSSM_BOUNDARY_COMMIT_UB_MATRICES * block_k * matrix_element_size
            max_rows = max(1, get_ub_size_bytes() // bytes_per_row - RECOVERSSM_COMMIT_UB_HEADROOM_ROWS)
            boundary_tile = min(RECOVERSSM_VALUE_TILE, 1 << (max_rows.bit_length() - 1))
            boundary_block_v = min(triton.next_power_of_2(value_dim), boundary_tile)
            boundary_meta = {**commit_meta, "BV": boundary_block_v}
            boundary_grid = (
                grid
                if is_a5
                else (triton.cdiv(value_dim, boundary_block_v) * fold_layers * num_heads * batch,)
            )
            _commit_kda_state_kernel[boundary_grid](
                *commit_prefix_args,
                self.boundary_commit_lens,
                *commit_suffix_args,
                **boundary_meta,
                ALIGN_MODE=True,
                **ordinary_options,
            )


@triton.heuristics({"HAS_EAGER": lambda args: args["eager_ptr"] is not None})
@triton.jit
def _defer_commit_kernel(
    state_indices_ptr,
    commit_lens_ptr,
    state_commit_lens_ptr,
    boundary_commit_lens_ptr,
    record_rows_ptr,
    pending_ptr,
    eager_ptr,
    null_block_id,
    stride_state_indices,
    HAS_EAGER: tl.constexpr,
):
    """Deferred RecoverSSM after a plan: request b's commit length becomes the
    pending replay of its record slot (and no commit runs for it), unless the row
    is committed now (``eager``: pending 0, the plan kept). Rows without a state
    slot (padding, dummy batches) or a record slot leave every pending count."""
    spec_idx = tl.program_id(0)
    record_row = tl.load(record_rows_ptr + spec_idx)
    source_state_idx = tl.load(state_indices_ptr + spec_idx * stride_state_indices)
    if (record_row < 0) | (source_state_idx <= null_block_id):
        return
    commit_len = tl.load(commit_lens_ptr + spec_idx)
    eager = False
    if HAS_EAGER:
        eager = tl.load(eager_ptr + spec_idx) != 0
    if eager:
        tl.store(pending_ptr + record_row, 0)
    else:
        tl.store(pending_ptr + record_row, commit_len)
        # Defer every commit lens the fold kernels read; align mode uses
        # state_commit_lens/boundary_commit_lens instead of commit_lens.
        tl.store(commit_lens_ptr + spec_idx, 0)
        tl.store(state_commit_lens_ptr + spec_idx, 0)
        tl.store(boundary_commit_lens_ptr + spec_idx, 0)


@triton.jit
def _prepare_flush_plan_kernel(
    state_indices_ptr,
    record_rows_ptr,
    pending_ptr,
    commit_lens_ptr,
    final_state_indices_ptr,
    boundary_state_indices_ptr,
    boundary_recovery_lens_ptr,
    null_block_id,
    stride_state_indices,
    SPEC_QUERY_LEN: tl.constexpr,
):
    """The commit plan folding each request's pending replay into its checkpoint
    in place (deferred RecoverSSM steps that the stock verify runs)."""
    spec_idx = tl.program_id(0)
    source_state_idx = tl.load(state_indices_ptr + spec_idx * stride_state_indices).to(tl.int64)
    record_row = tl.load(record_rows_ptr + spec_idx)
    commit_len = 0
    if record_row >= 0:
        commit_len = tl.load(pending_ptr + record_row)
    commit_len = tl.minimum(tl.maximum(commit_len, 0), SPEC_QUERY_LEN)
    valid = (source_state_idx > null_block_id) & (commit_len > 0)
    tl.store(commit_lens_ptr + spec_idx, tl.where(valid, commit_len, 0))
    tl.store(final_state_indices_ptr + spec_idx, source_state_idx)
    tl.store(boundary_state_indices_ptr + spec_idx, null_block_id)
    tl.store(boundary_recovery_lens_ptr + spec_idx, 0)


__all__ = [
    "KDARecoverSSMCommitContext",
    "allocate_kda_decay_cache",
    "allocate_kda_verify_caches",
    "kda_recoverssm_verify",
    "_defer_commit_kernel",
    "_prepare_flush_plan_kernel",
]
