# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serving (stock verify + framework commit) vs TileLang deferred RecoverSSM step latency.

The paths from this checkout, timed per engine step (``production`` against
``tilelang`` unless ``--only`` says otherwise):

* ``immediate``: the stock Triton verify per layer plus the full Triton
  state commit (the commit kernel folds the accepted records in).
* ``tilelang``: the TileLang fused-replay verify per layer (it folds the
  previous step's pending records in-kernel) plus the TileLang commit for
  whatever rows the per-row gate folded on the spot.
* ``production``: the stock TileLang verify plus the framework's commit. In
  ``--cache-mode align`` (prefix caching) that is the Triton aligned commit,
  and the rows near a mamba block boundary commit at once as in serving.

Protocol (from the deferred RecoverSSM benches): each path runs two
order-balanced ABBA executions per pair, each case settles the card with
``--settle`` seconds of sustained steps first, and durations are the pure
device execution times read from the ``kernel_details.csv`` that
``torch_npu.profiler`` (Level0) exports. Verify is the median of the
per-execution mean over the L layer calls, the commit runs once across
the layers, and the total is the median of each execution's sum.
The commit plan and conv compaction are no-op'd while measuring; the
deferred path restores its warmup replay plan from a snapshot, so both
sides replay/commit the same counts every execution.

In ``--cache-mode align`` the table adds the serving estimate: the step
time the boundary policy settles on. It weighs the measured defer step
(every row clear of a block boundary), flush step (a boundary row with
records pending) and stock step by each one's steady-state share.
"""

import argparse
import contextlib
import csv
import faulthandler
import gc
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

# Running this file as a script puts tests/ut/ops first on sys.path, where the
# tilelang/ test-package directory shadows the installed TileLang distribution.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_SCRIPT_DIR, "tilelang")):
    sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry or os.getcwd()) != _SCRIPT_DIR]

import torch  # noqa: E402
import torch_npu  # noqa: E402, F401
from torch_npu.profiler import (  # noqa: E402
    ProfilerActivity,
    profile,
    tensorboard_trace_handler,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first  # noqa: E402
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry  # noqa: E402
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager  # noqa: E402

import vllm_ascend.ops.triton.kda.recoverssm as recoverssm_module  # noqa: E402
from vllm_ascend.device.device_config import is_950  # noqa: E402
from vllm_ascend.ops.tilelang import HAS_TILELANG  # noqa: E402
from vllm_ascend.ops.tilelang.kimi import kda_recoverssm as tilelang_verify  # noqa: E402
from vllm_ascend.ops.tilelang.kimi.kda_recoverssm import VerifyCompileKey  # noqa: E402
from vllm_ascend.ops.tilelang.kimi.kda_recoverssm import kda_recoverssm_verify as tilelang_verify_call  # noqa: E402
from vllm_ascend.ops.triton.kda.recoverssm import (  # noqa: E402
    DEFER_MAX_SPEC_QUERY_LEN,
    DEFER_MIN_SPEC_QUERY_LEN,
    DEFER_MIN_TASKS,
    KDARecoverSSMCommitContext,
    kda_recoverssm_verify,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402

init_device_properties_triton()

# B, L, H, K, V, Q
SHAPES = (
    (30, 23, 12, 128, 128, 4),
    (12, 11, 32, 128, 128, 6),
    (12, 11, 64, 128, 128, 6),
)
# The serving range the accuracy sweep covers, at the layer counts that show
# the per-step cost: one layer isolates a single verify/commit pair, and the
# full stack shows what the engine pays per decode step.
SWEEP_SHAPES = (
    (1, 1, 1, 128, 128, 4),
    (1, 1, 96, 128, 128, 4),
    (1, 23, 96, 128, 128, 4),
    (4, 23, 8, 128, 128, 4),
    (8, 1, 96, 128, 128, 4),
    (16, 4, 64, 128, 128, 4),
    (30, 23, 12, 128, 128, 4),
    (30, 1, 96, 128, 128, 4),
    (64, 1, 96, 128, 128, 4),
    (128, 4, 32, 128, 128, 4),
    (128, 1, 96, 128, 128, 4),
    (256, 1, 96, 128, 128, 4),
    (512, 1, 12, 128, 128, 4),
    (512, 1, 96, 128, 128, 4),
)
PATTERNS = ("full", "mixed ramp", "0/full alternating", "0/full clustered")
LOWER_BOUND = -5.0
# Serving checkpoint pools pad each page to a 128-byte boundary; the value is
# heads * HEAD_DIM * HEAD_DIM rounded up to that boundary.
SERVING_PAGE_STRIDE = {32: 625152, 64: 1250304, 96: 1875456}
# prepare_commit_plan must keep running: it recomputes commit_lens from the
# counts, and the deferred gate stages those lens into the next verify's fold.
# Its kernel name matches neither mark below, so it is never attributed.
PLAN_KERNELS = ("compact_conv_state",)
TRACE_ROOT = "npu_profile_trace"
TRACE_CSVS = ("kernel_details.csv", "op_summary.csv")
VERIFY_MARKS = ("recoverssm_verify", "kda_recoverssm_verify_cube")
COMMIT_MARKS = ("commit_kda_state", "kda_commit")
# The plan kernel refills these every commit; the gate then masks the
# deferred rows, so a measured execution restores them first.
PLAN_BUFFERS = (
    "commit_lens",
    "final_state_indices",
    "state_commit_lens",
    "boundary_commit_lens",
    "boundary_state_indices",
    "boundary_recovery_lens",
)
# The gate books the deferred counts here; staging consumes them.
REPLAY_BUFFERS = ("pending", "owner", "owner_slot")
PATHS = ("immediate", "production", "tilelang")
# The serving comparison: the stock verify plus the framework's commit
# against the fused replay. The all-Triton path is opt-in.
DEFAULT_PATHS = ("production", "tilelang")


def _profiler_options() -> dict:
    """Level0 (kernel durations only) where this torch_npu has it."""
    try:
        from torch_npu.profiler import AiCMetrics, ProfilerLevel, _ExperimentalConfig

        return {
            "experimental_config": _ExperimentalConfig(
                profiler_level=ProfilerLevel.Level0,
                aic_metrics=AiCMetrics.AiCoreNone,
            )
        }
    except (ImportError, AttributeError, TypeError, ValueError):
        return {}


def acceptance_counts(pattern: str, batch: int, spec_query_len: int) -> list[int]:
    if pattern.startswith("accept "):
        # Spread rate * window over the rows so the mean matches the label.
        rate = float(pattern.split()[1])
        total = int(rate * spec_query_len * batch + 0.5)
        base, extra = divmod(total, batch)
        return [base + (1 if index < extra else 0) for index in range(batch)]
    if pattern == "full":
        return [spec_query_len] * batch
    if pattern == "mixed ramp":
        return [index % (spec_query_len + 1) for index in range(batch)]
    if pattern == "0/full alternating":
        return [spec_query_len if index % 2 == 0 else 0 for index in range(batch)]
    if pattern == "0/full clustered":
        return [0 if index < batch // 2 else spec_query_len for index in range(batch)]
    raise ValueError(f"unknown acceptance pattern: {pattern}")


def align_positions(batch: int, block_size: int) -> torch.Tensor:
    """Each row's computed tokens within its mamba block, spread over the
    block so the eager share matches a steady-state serving step."""
    return (2 * torch.arange(batch) + 1) * block_size // (2 * batch)


def clear_positions(batch: int, block_size: int, spec_query_len: int) -> torch.Tensor:
    """Row positions inside the block's boundary-free interior: every row
    defers, which is the step the fused path is built for."""
    low, high = 2 * spec_query_len + 1, block_size - 4 * spec_query_len - 1
    return low + (high - low) * (2 * torch.arange(batch) + 1) // (2 * batch)


def near_rows(batch: int, spec_query_len: int, block_size: int) -> int:
    """Rows a crossing step has near a boundary in steady state."""
    return min(batch, max(1, round(batch * 6 * spec_query_len / block_size)))


def defer_probability(batch: int, spec_query_len: int, block_size: int) -> float:
    """Steady-state share of steps with every row clear of a boundary: a
    row's offset in its block is uniform and the mask spans six windows
    around each boundary."""
    return (1 - min(6 * spec_query_len, block_size) / block_size) ** batch


def boundary_eager_mask(positions: torch.Tensor, spec_query_len: int, block_size: int) -> torch.Tensor:
    """Rows whose step window reaches a block boundary commit at once (the
    fused replay writes no boundary snapshot), or whose next step would: the
    metadata builder's margin."""
    margin = 2 * spec_query_len
    low = positions - margin
    high = positions + 2 * spec_query_len + margin
    near = (low < 0) | (low.clamp(min=0) // block_size != high // block_size)
    return near.to(torch.int32)


@dataclass
class AlignPlan:
    """The align-mode (prefix caching) commit metadata of one case."""

    request_indices: torch.Tensor
    block_table: torch.Tensor
    num_computed_tokens: torch.Tensor
    block_size: int
    eager: torch.Tensor
    # A crossing step keeps only its boundary rows eager; the rest defer.
    crossing: bool


@dataclass
class Case:
    label: str
    layers: list
    context: Any
    starts: torch.Tensor
    indices: torch.Tensor
    counts: torch.Tensor
    outputs: list
    resets: list
    defer: bool = True
    # "auto" keeps the framework's choice (TileLang commit on Ascend 950);
    # "triton" forces the stock Triton commit so a TileLang verify can be
    # measured against the stronger commit baseline.
    # "tilelang" keeps the TileLang commit for the stock Triton verify too,
    # which is what serving actually runs on Ascend 950 today.
    commit_impl: str = "auto"
    # Deferred-only steady state: the gate consumed the plan in the last
    # warmup step, so measured executions restore it from this snapshot.
    plan: tuple[torch.Tensor, ...] | None = field(default=None, repr=False)
    replay_plan: tuple[torch.Tensor, ...] = ()
    shape: tuple = ()
    pattern: str = ""
    align: AlignPlan | None = None
    # "spread" is the layout the table's own columns measure; "clear" and
    # "cross" isolate the defer and the flush step for the serving estimate.
    variant: str = "spread"

    @property
    def key(self) -> str:
        return self.label if self.variant == "spread" else f"{self.label}:{self.variant}"

    def launch_verify_layer(self, layer) -> None:
        records = layer.recoverssm_records
        verify = tilelang_verify_call if self.label != "immediate" else kda_recoverssm_verify
        verify(
            *layer.verify_inputs,
            layer.gate_lower_bound,
            layer.kv_cache[1],
            records.correction,
            records.key_gate,
            self.starts,
            self.indices,
            layer.spec_query_len,
            out=layer.verify_out,
            decay_cache=records.decay_cache,
            normalized_key_cache=records.normalized_key_cache,
        )

    def launch_verify(self) -> None:
        for layer in self.layers:
            self.launch_verify_layer(layer)

    def commit(self) -> None:
        # The stock path keeps its Triton commit unless the caller asked for
        # the framework's own Ascend 950 upgrade, so both combinations of
        # verify and commit implementations stay measurable.
        saved = recoverssm_module.HAS_TILELANG
        if self.commit_impl == "triton" or (self.label == "immediate" and self.commit_impl != "tilelang"):
            recoverssm_module.HAS_TILELANG = False
        try:
            align = self.align
            if align is None:
                self.context.commit(self.counts, self.indices, self.starts)
            else:
                self.context.commit(
                    self.counts,
                    self.indices,
                    self.starts,
                    request_indices=align.request_indices,
                    block_table=align.block_table,
                    num_computed_tokens=align.num_computed_tokens,
                    mamba_block_size=align.block_size,
                )
        finally:
            recoverssm_module.HAS_TILELANG = saved

    def stage(self) -> None:
        replay = self.context.deferred_replay
        if self.defer and self.label == "tilelang" and replay is not None:
            # Identity slots, exactly what a pure speculative decode step
            # stages; the counts the previous commit deferred are the replay
            # lens the verify wrapper injects below.
            align = self.align
            eager = None if align is None else align.eager
            replay.stage(
                self.indices.shape[0],
                None if align is None else align.request_indices,
                self.indices,
                eager,
            )

    def step(self, stage_sync: bool = False) -> None:
        """One engine step (warmup only): stage, verify, then commit.

        With ``stage_sync`` each stage synchronizes, so an async aicore fault
        names the stage that raised it instead of surfacing three launches
        later. It is a diagnostic mode: it serializes the pipeline and must
        not be used for the measured executions.
        """
        self.stage()
        if stage_sync:
            torch.npu.synchronize()
        self.launch_verify()
        if stage_sync:
            torch.npu.synchronize()
        self.commit()
        if stage_sync:
            torch.npu.synchronize()

    def snapshot_plan(self) -> None:
        context = self.context
        self.plan = tuple(getattr(context, name).clone() for name in PLAN_BUFFERS)
        replay = getattr(context, "deferred_replay", None)
        self.replay_plan = tuple(getattr(replay, name).clone() for name in REPLAY_BUFFERS) if replay is not None else ()

    def arm_replay(self) -> None:
        context = self.context
        for saved, name in zip(self.plan, PLAN_BUFFERS):
            getattr(context, name).copy_(saved)
        replay = getattr(context, "deferred_replay", None)
        if replay is not None:
            for saved, name in zip(self.replay_plan, REPLAY_BUFFERS):
                getattr(replay, name).copy_(saved)

    def reset_state(self) -> None:
        for layer, (initial_state, initial_conv) in zip(self.layers, self.resets):
            layer.kv_cache[1].copy_(initial_state)
            layer.kv_cache[0].copy_(initial_conv)

    def enter_steady_state(self) -> None:
        """Book one deferred step, snapshot the plan, and prove that staging
        the snapshot folds rows: each measured execution restores it first."""
        if not (self.defer and self.label == "tilelang"):
            return
        replay = self.context.deferred_replay
        self.stage()
        self.commit()
        torch.npu.synchronize()
        self.snapshot_plan()
        self.arm_replay()
        self.stage()
        torch.npu.synchronize()
        staged = replay.lens[: self.indices.shape[0]]
        deferred = torch.ones_like(self.counts, dtype=torch.bool)
        if self.align is not None:
            deferred = self.align.eager == 0
        expects_fold = bool(((self.counts > 0) & deferred).any().item())
        if expects_fold and not bool((staged > 0).any().item()):
            raise RuntimeError(
                f"deferred plan for {self.shape} {self.pattern} staged no pending fold"
                f" (replay_lens={staged.tolist()[:8]}); the fused path would not be measured"
            )
        self.commit()
        torch.npu.synchronize()

    def queue_execution(self) -> None:
        """One measured engine step: clean state, restored plan, stage, verify, commit."""
        self.reset_state()
        if self.defer and self.label == "tilelang":
            self.arm_replay()
        self.stage()
        self.launch_verify()
        self.commit()


def build_case(
    shape: tuple,
    pattern: str,
    label: str,
    num_layers: int | None = None,
    defer: bool = True,
    commit_impl: str = "auto",
    seed: int | None = None,
    scale: float = 1.0,
    warm_replay_only: bool = False,
    align: bool = False,
    block_size: int = 128,
    variant: str = "spread",
) -> Case:
    batch, shape_layers, heads, key_dim, value_dim, spec_query_len = shape
    num_layers = num_layers or shape_layers
    if key_dim != value_dim:
        raise ValueError("the table only covers square K/V heads")
    device, dtype = "npu", torch.bfloat16
    # Align mode gives every row a second block for the boundary commit.
    slots = 2 * batch + 2 if align else batch + 2
    page_stride = SERVING_PAGE_STRIDE.get(heads)
    wide_stride = None if page_stride is None else 2 * page_stride
    torch.manual_seed(20261126 + num_layers if seed is None else seed)

    def allocate(shape, dtype, strides):
        if page_stride is None:
            return torch.empty(shape, dtype=dtype, device=device)
        return torch.empty_strided(shape, strides, dtype=dtype, device=device)

    starts = torch.arange(batch + 1, dtype=torch.int32, device=device) * spec_query_len
    indices = torch.arange(1, batch + 1, dtype=torch.int32, device=device)
    counts = torch.tensor(
        acceptance_counts(pattern, batch, spec_query_len),
        dtype=torch.int32,
        device=device,
    )
    align_plan = None
    if align:
        block_table = torch.stack((torch.arange(1, batch + 1), torch.arange(batch + 1, 2 * batch + 1)), dim=1)
        positions = align_positions(batch, block_size)
        if variant == "clear":
            positions = clear_positions(batch, block_size, spec_query_len)
        elif variant == "cross":
            positions = clear_positions(batch, block_size, spec_query_len)
            near = near_rows(batch, spec_query_len, block_size)
            positions[:near] = block_size - 1 - torch.arange(near)
        eager = boundary_eager_mask(positions, spec_query_len, block_size)
        align_plan = AlignPlan(
            request_indices=torch.arange(batch, dtype=torch.int32, device=device),
            block_table=block_table.to(torch.int32).to(device),
            num_computed_tokens=positions.to(torch.int32).to(device),
            block_size=block_size,
            eager=eager.to(device),
            crossing=bool(eager.any()),
        )
    layers, outputs, resets = [], [], []
    for _ in range(num_layers):
        state = allocate(
            (slots, heads, value_dim, key_dim),
            torch.float32,
            (page_stride, value_dim * key_dim, key_dim, 1),
        )
        state.copy_(torch.randn(state.shape, dtype=torch.float32, device=device) * 0.05 * scale)
        # TileLang verify and commit require dense record caches; the serving
        # page-stride views live only in the checkpoint pool.
        correction = torch.empty((slots, heads, spec_query_len, value_dim), dtype=torch.float32, device=device)
        correction.copy_(torch.randn(correction.shape, dtype=torch.float32, device=device) * 0.05 * scale)
        kg = torch.empty((slots, heads, spec_query_len, 2 * key_dim), dtype=dtype, device=device)
        kg.copy_(torch.randn(kg.shape, dtype=dtype, device=device) * 0.1 * scale)
        decay = torch.empty((slots, heads, spec_query_len, key_dim), dtype=torch.bfloat16, device=device)
        decay.copy_(torch.rand(decay.shape, dtype=dtype, device=device))
        normalized_key = torch.empty_like(decay)
        normalized_key.copy_(torch.randn(normalized_key.shape, dtype=dtype, device=device) * 0.05 * scale)
        conv = allocate(
            (slots, 3 * heads * key_dim, spec_query_len + 2),
            dtype,
            (wide_stride, 1, 3 * heads * key_dim),
        )
        conv.copy_(torch.randn(conv.shape, dtype=dtype, device=device) * scale)
        stored_conv = conv if is_conv_state_dim_first() else conv.transpose(-1, -2)
        # Kimi serves Q/K/V packed in one projection with raw_g separate; the
        # TileLang fast path requires exactly this layout (or it falls back).
        qkv = torch.randn(1, batch * spec_query_len, 3 * heads * key_dim, dtype=dtype, device=device)
        q, k, v = (part.view(1, batch * spec_query_len, heads, key_dim) for part in qkv.split(heads * key_dim, dim=-1))
        raw_g = torch.randn(1, batch * spec_query_len, heads, key_dim, dtype=dtype, device=device)
        raw_beta = torch.randn(1, batch * spec_query_len, heads, dtype=dtype, device=device)
        a_log = torch.randn(heads, device=device) * 0.1
        dt_bias = torch.randn(heads * key_dim, device=device) * 0.1
        records = SimpleNamespace(
            correction=correction,
            key_gate=kg,
            decay_cache=decay,
            normalized_key_cache=normalized_key,
        )
        layer = SimpleNamespace(
            kv_cache=(stored_conv, state),
            recoverssm_records=records,
            A_log=a_log,
            dt_bias=dt_bias,
            gate_lower_bound=LOWER_BOUND,
            local_num_heads=heads,
            head_dim=key_dim,
            spec_query_len=spec_query_len,
            verify_inputs=(q, k, v, raw_g, raw_beta, a_log, dt_bias),
            # A zero sentinel separates "kernel never wrote this token"
            # from "kernel wrote a non-finite value".
            verify_out=torch.zeros_like(v),
        )
        layers.append(layer)
        outputs.append(layer.verify_out)
        resets.append((state.clone(), stored_conv.clone()))
    context = KDARecoverSSMCommitContext.create(layers, spec_query_len=spec_query_len, max_num_reqs=batch)
    if label != "immediate":
        tilelang_verify.prepare_kda_verify(layers)
        # Warm only the keys this case launches: full warmup would compile
        # every (batch, stride, replay) combination for 20+ minutes.
        heads_dim = heads * 128
        replays = {"production": (False,), "tilelang": (False, True)}
        if warm_replay_only:
            replays = {**replays, "tilelang": (True,)}
        keys = [
            VerifyCompileKey(
                True, indices.stride(0), heads_dim, True, torch.bfloat16, replay, batch if replay else None
            )
            for replay in replays[label]
        ]
        registry = JitWarmupRegistry(None)
        with registry.activate():
            # The commit kernel's one-time TileLang build must sit inside the
            # active registry, or it compiles silently outside the progress bar.
            tilelang_verify.prepare_tilelang_commit(context)
            commit_key = tilelang_verify._tilelang_commit_key(context, indices.stride(0))
            context.tilelang_commit["kernel"].register_warmup((commit_key,))
            tilelang_verify.register_kda_verify({str(index): layer for index, layer in enumerate(layers)}, keys=keys)
        registry.warmup()
        owner = getattr(layers[0].recoverssm_records.correction, tilelang_verify.VERIFY_OWNER_ATTRIBUTE, None)
        if owner is None or owner.kernel is None:
            raise RuntimeError(
                "TileLang KDA verify layout was rejected (window must be 2.."
                f"{tilelang_verify.MAX_VERIFY_WINDOW}); check the bench's record layouts"
            )
    return Case(
        defer=defer,
        label=label,
        commit_impl=commit_impl,
        layers=layers,
        context=context,
        starts=starts,
        indices=indices,
        counts=counts,
        outputs=outputs,
        resets=resets,
        shape=shape,
        pattern=pattern,
        align=align_plan,
        variant=variant,
    )


@contextlib.contextmanager
def skipped_kernels(module, names):
    class Skip:
        def __call__(self, *args, **kwargs):
            return None

        def __getitem__(self, grid):
            return self

    originals = [(name, getattr(module, name, None)) for name in names]
    try:
        for name, original in originals:
            if original is not None:
                setattr(module, name, Skip())
        yield
    finally:
        for name, original in originals:
            if original is not None:
                setattr(module, name, original)


def _trace_csvs(root: str) -> set[str]:
    # Profiler directories are named <host>_<pid>_<time>_ascend_pt. Only this
    # process's directories count: a concurrent bench in the same checkout
    # would otherwise feed its kernels into this run's execution count.
    own = f"_{os.getpid()}_"
    found = set()
    for dirpath, _, names in os.walk(root):
        if own not in os.path.relpath(dirpath, root).split(os.sep)[0]:
            continue
        for name in names:
            if name in TRACE_CSVS:
                found.add(os.path.join(dirpath, name))
    return found


def _new_kernel_rows(root: str, known: set[str]) -> list[tuple[str, float, float]]:
    """(name, duration us, start us) rows from the trace this case wrote."""
    fresh: dict[str, list[str]] = {}
    for path in _trace_csvs(root) - known:
        fresh.setdefault(os.path.dirname(path), []).append(path)
    picked = []
    for _, paths in sorted(fresh.items()):
        for preferred in TRACE_CSVS:
            match = [p for p in paths if os.path.basename(p) == preferred]
            if match:
                picked.append(match[0])
                break
    if not picked:
        raise RuntimeError(
            f"torch_npu.profiler wrote no trace CSV under {root!r};"
            " check that profiling (MSPTI) is available on this system"
        )
    rows = []
    for path in picked:
        rows.extend(_read_kernel_rows(path))
    rows.sort(key=lambda row: row[2])
    return rows


def _read_kernel_rows(path: str) -> list[tuple[str, float, float]]:
    with open(path, newline="", encoding="utf-8") as handle:
        records = list(csv.reader(handle))
    if len(records) < 2:
        return []
    header = [column.strip().lower() for column in records[0]]
    marks = VERIFY_MARKS + COMMIT_MARKS
    name_col = None
    for col in range(len(records[0])):
        if any(len(record) > col and any(mark in record[col] for mark in marks) for record in records[1:]):
            name_col = col
            break
    duration_col = start_col = None
    for col, column in enumerate(header):
        if duration_col is None and "duration" in column:
            duration_col = col
        elif start_col is None and "start" in column:
            start_col = col
    if name_col is None or duration_col is None:
        raise RuntimeError(f"unrecognized trace CSV {path!r}: header {header[:8]}")
    rows = []
    for position, record in enumerate(records[1:]):
        if len(record) <= max(name_col, duration_col):
            continue
        name = record[name_col]
        if not any(mark in name for mark in marks):
            continue
        start = float(record[start_col]) if start_col is not None and len(record) > start_col else float(position)
        rows.append((name, float(record[duration_col]), start))
    return rows


def _assign_rows(rows: list[tuple[str, float, float]], sequence: list[str]) -> dict[str, list]:
    """Walk the trace in execution order: the verify kernels of one
    execution, then its commit kernel(s).

    Both counts vary: the TileLang commit launches one kernel per layer, the
    stock Triton commit covers every layer in one launch, and a large batch
    splits the verify into extra launches. Consuming each mark's run keeps the
    per-execution attribution correct without predicting either count.
    """
    records = {label: [] for label in dict.fromkeys(sequence)}
    position = 0
    for label in sequence:
        verify = []
        while position < len(rows) and any(mark in rows[position][0] for mark in VERIFY_MARKS):
            name, duration, _ = rows[position]
            verify.append(duration)
            position += 1
        if not verify:
            raise RuntimeError(f"expected a verify kernel at trace row {position}")
        commit_us = 0.0
        while position < len(rows) and any(mark in rows[position][0] for mark in COMMIT_MARKS):
            name, duration, _ = rows[position]
            commit_us += duration
            position += 1
        records[label].append((verify, commit_us))
    if position != len(rows):
        raise RuntimeError(f"the trace holds {len(rows)} measured kernels but the run sequence accounts for {position}")
    return records


def _medians(records: list) -> tuple:
    verify_means, commit_times, totals = [], [], []
    for verify_us, commit_us in records:
        verify_means.append(sum(verify_us) / len(verify_us))
        commit_times.append(commit_us)
        totals.append(sum(verify_us) + commit_us)
    return (
        statistics.median(verify_means),
        statistics.median(commit_times),
        statistics.median(totals),
    )


def serving_estimate(stats: dict, shape: tuple, pattern: str, block_size: int) -> tuple | None:
    """(P(defer), serving, no-defer) step times under the boundary policy,
    or None when the run measured no fused path."""
    batch, _, heads, _, _, spec_query_len = shape
    defer, flush = stats.get("tilelang:clear"), stats.get("tilelang") or stats.get("tilelang:cross")
    stock_clear = stats.get("production:clear")
    stock_cross = stats.get("production") or stats.get("production:cross")
    if defer is None or flush is None or stock_clear is None or stock_cross is None:
        return None
    clear = defer_probability(batch, spec_query_len, block_size)
    no_defer = clear * stock_clear[2] + (1 - clear) * stock_cross[2]
    if batch * heads < DEFER_MIN_TASKS or not (DEFER_MIN_SPEC_QUERY_LEN <= spec_query_len <= DEFER_MAX_SPEC_QUERY_LEN):
        return 0.0, no_defer, no_defer
    # A crossing step almost always inherits pending records: the clear rows
    # of the steps before it deferred them.
    pending = 1.0 if any(count > 0 for count in acceptance_counts(pattern, batch, spec_query_len)) else 0.0
    serving = clear * defer[2] + (1 - clear) * (pending * flush[2] + (1 - pending) * stock_cross[2])
    return clear, serving, no_defer


@torch.inference_mode()
def measure_case(args: argparse.Namespace, shape: tuple, pattern: str) -> dict:
    wanted = args.only.split(",") if args.only else list(DEFAULT_PATHS)
    variants = [(label, "spread") for label in wanted]
    spread_variant = None
    if args.cache_mode == "align":
        batch, _, _, _, _, spec_query_len = shape
        spread = boundary_eager_mask(align_positions(batch, args.block_size), spec_query_len, args.block_size)
        spread_variant = "cross" if bool(spread.any()) else "clear"
        if not args.no_defer and "tilelang" in wanted:
            # The spread layout is one step type; the serving estimate needs
            # the other one for the fused path and both for the stock path.
            other = "clear" if spread_variant == "cross" else "cross"
            variants.append(("tilelang", other))
            variants += [
                ("production", variant)
                for variant in ("clear", "cross")
                if not ("production" in wanted and variant == spread_variant)
            ]
            if "production" not in wanted:
                # The serving estimate compares the same layout on both paths.
                variants.append(("production", "spread"))
    cases = tuple(
        build_case(
            shape,
            pattern,
            label,
            args.layers,
            not args.no_defer,
            args.commit,
            warm_replay_only=not args.no_defer,
            align=args.cache_mode == "align",
            block_size=args.block_size,
            variant=variant,
        )
        for label, variant in variants
    )
    for case in cases:
        # Sustained real steps settle the frequency governor and put the
        # deferred path in steady state (its pending counts equal counts).
        deadline = time.perf_counter() + args.settle
        steps = 0
        while steps < 1 or time.perf_counter() < deadline:
            case.step(stage_sync=not args.no_sync_steps)
            steps += 1
        torch.npu.synchronize()
        bad = []
        for layer, output in enumerate(case.outputs):
            finite = torch.isfinite(output)
            if not bool(finite.all().item()):
                values = output[~finite].flatten()
                bad_index = torch.nonzero(~finite)
                tokens = sorted({int(index[1]) for index in bad_index})
                heads = sorted({int(index[2]) for index in bad_index})
                bad.append(
                    (
                        layer,
                        int(values.numel()),
                        bool(torch.isnan(values).any().item()),
                        bool(torch.isinf(values).any().item()),
                        values[:4].tolist(),
                        bad_index[:4].tolist(),
                        tokens,
                        heads,
                    )
                )
        if bad:
            replay = getattr(case.context, "deferred_replay", None)
            lens = replay.lens[: case.indices.shape[0]].tolist() if replay is not None else []
            rows = replay.rows[: case.indices.shape[0]].tolist() if replay is not None else []
            raise RuntimeError(
                f"non-finite verify output for {shape} {pattern} ({case.label}):"
                f" {bad[:4]} replay_lens={lens[:8]} replay_rows={rows[:8]}"
            )
    for case in cases:
        case.enter_steady_state()

    # ABBA: each path runs once first and once second per pair, so ordering
    # cannot bias the medians. The kernels land in the trace in exactly
    # this order, which is how rows are attributed to a path.
    keys = [case.key for case in cases]
    sequence = []
    for _ in range(args.pairs):
        sequence += keys + keys[::-1]
    by_key = {case.key: case for case in cases}
    known = _trace_csvs(TRACE_ROOT)
    with (
        profile(
            activities=[ProfilerActivity.NPU],
            on_trace_ready=tensorboard_trace_handler(TRACE_ROOT),
            **_profiler_options(),
        ),
        skipped_kernels(recoverssm_module, PLAN_KERNELS),
    ):
        for key in sequence:
            by_key[key].queue_execution()
        torch.npu.synchronize()
    rows = _new_kernel_rows(TRACE_ROOT, known)
    records = _assign_rows(rows, sequence)
    result = {key: _medians(entries) for key, entries in records.items()}
    if spread_variant is not None:
        for label in wanted:
            result.setdefault(f"{label}:{spread_variant}", result[label])
        if "production" in result:
            result.setdefault(f"production:{spread_variant}", result["production"])
    # Context creation registers them; drop the references so a scan's
    # cases free their caches instead of leaking through the registry.
    recoverssm_module._commit_contexts.clear()
    del cases
    gc.collect()
    torch.npu.empty_cache()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=12, help="order-balanced ABBA pairs per case")
    parser.add_argument(
        "--settle",
        type=float,
        default=1.0,
        help="seconds of warmup per case to settle the frequency governor",
    )
    parser.add_argument("--filter", type=str, help="substring filter for case labels")
    parser.add_argument(
        "--accept",
        type=float,
        help="mean accepted fraction of the window (0..1) instead of the fixed patterns",
    )
    parser.add_argument(
        "--only",
        type=str,
        help="comma-separated paths among immediate, production, tilelang"
        f" (default {','.join(DEFAULT_PATHS)}); the table compares the first against the last",
    )
    parser.add_argument(
        "--cache-mode",
        choices=["none", "align"],
        default="align",
        help="'align' (default) is the prefix-caching serving layout: a mamba block"
        " table, and only the rows near a block boundary commit at once",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=128,
        help="mamba block size for --cache-mode align (serving's --block-size)",
    )
    parser.add_argument(
        "--step",
        choices=["spread", "clear", "cross"],
        default="spread",
        help="which align-mode step the table's columns measure: the spread layout"
        " (default), the defer step with every row clear of a boundary, or the flush step",
    )
    parser.add_argument(
        "--no-sync-steps",
        action="store_true",
        help="skip the per-step synchronize during settle (it is on by default so a fault names its stage)",
    )
    parser.add_argument(
        "--layers",
        type=int,
        help="override the layer count to bisect a per-layer fault",
    )
    parser.add_argument(
        "--heads",
        type=int,
        help="override the head count to probe a pair-distribution branch",
    )
    parser.add_argument(
        "--shape",
        help="override the case as batch/layers/heads/window, e.g. 3/23/96/4",
    )
    parser.add_argument(
        "--sweep",
        nargs="?",
        const="",
        help="comma-separated batch/layers/heads/window cases; bare --sweep uses the built-in list",
    )
    parser.add_argument(
        "--no-defer",
        action="store_true",
        help="measure TileLang verify and commit without the fused replay fold",
    )
    parser.add_argument(
        "--commit",
        choices=["auto", "triton", "tilelang"],
        default="auto",
        help="'triton' forces the stock Triton commit for the tilelang path too;"
        " 'tilelang' keeps the TileLang commit for the immediate path too",
    )
    args = parser.parse_args()
    if args.accept is not None and not 0.0 <= args.accept <= 1.0:
        parser.error("--accept expects a fraction in [0, 1]")
    if args.only is not None:
        labels = args.only.split(",")
        if len(set(labels)) != len(labels) or any(label not in PATHS for label in labels):
            parser.error(f"--only expects distinct paths among {', '.join(PATHS)}")
    return args


def shape_label(shape: tuple) -> str:
    batch, num_layers, heads, _, _, spec_query_len = shape
    return f"{batch} / {num_layers} / {heads} / {spec_query_len}"


def parse_sweep(text: str) -> tuple:
    shapes = []
    for item in text.split(","):
        parts = [int(part) for part in item.split("/")]
        if len(parts) != 4:
            raise SystemExit("--sweep expects batch/layers/heads/window entries")
        batch, layers, heads, query_len = parts
        shapes.append((batch, layers, heads, 128, 128, query_len))
    return tuple(shapes)


def measure_sweep(args: argparse.Namespace, shapes: tuple) -> None:
    """One row per shape: the serving path against the fused replay."""
    configs = (
        ("production", "production", "auto"),
        ("defer fused", "tilelang", "auto"),
    )
    print(
        f"| {'B / L / H / Q':>15} | {'production':>12} | {'defer fused':>12} | {'fused vs production':>19} |",
        f" {'P(defer)':>8} | {'serving':>12} | {'serving gain':>12} |",
        flush=True,
    )
    print("|---|---:|---:|---:|---:|---:|---:|", flush=True)
    for shape in shapes:
        totals, fused_split, estimate = {}, None, None
        for name, only, commit in configs:
            run = argparse.Namespace(**vars(args))
            run.only, run.commit = only, commit
            try:
                stats = measure_case(run, shape, "full")
            except (RuntimeError, AssertionError, ValueError) as error:
                print(f"{shape_label(shape)} {name}: {type(error).__name__}: {error}", flush=True)
                continue
            if only in stats:
                verify_us, commit_us, total = stats[only]
                totals[name] = total
                if name == "defer fused":
                    fused_split = (verify_us, commit_us)
                    estimate = serving_estimate(stats, shape, "full", args.block_size)
        cells = [f"| {shape_label(shape):>15}"]
        cells += ["| n/a" if totals.get(name) is None else f"| {totals[name]:10.2f} µs" for name, _, _ in configs]
        base, fused = totals.get("production"), totals.get("defer fused")
        cells.append("| n/a" if not base or fused is None else f"| {(base - fused) / base * 100:14.2f}%")
        if estimate is None:
            cells.append("| n/a | n/a | n/a")
        else:
            gain = (estimate[2] - estimate[1]) / estimate[2] * 100
            cells.append(f"| {estimate[0]:8.3f} | {estimate[1]:10.2f} µs | {gain:11.2f}%")
        print(" ".join(cells) + " |", flush=True)
        if fused_split is not None:
            print(f"{'':>15}  fused verify {fused_split[0]:.2f} µs, commit {fused_split[1]:.2f} µs", flush=True)


def main() -> None:
    args = parse_args()
    if not (HAS_TILELANG and is_950()):
        raise SystemExit("requires TileLang on Ascend 950")
    if not torch.npu.is_available():
        raise SystemExit("requires an Ascend NPU")
    torch.npu.set_device(0)
    init_workspace_manager(torch.device("npu", 0))
    # A stuck TileLang build is silent; dump the Python stack periodically so
    # a hang identifies itself instead of looking like a frozen progress bar.
    faulthandler.dump_traceback_later(180, repeat=True)
    print(f"operators: {recoverssm_module.__file__}")
    print("immediate : stock Triton verify + the Triton state commit")
    print("tilelang  : TileLang fused-replay verify + the commit of the rows its gate kept")
    print("production: stock TileLang verify + the framework's commit (serving without the defer)")
    if args.cache_mode == "align":
        print(f"cache     : align mode (prefix caching), mamba block size {args.block_size}")
    if args.commit == "triton":
        print("commit   : Triton commit forced for every path (--commit triton)")
    elif args.commit == "tilelang":
        print("commit   : TileLang commit forced for every path (--commit tilelang)")
    print(f"timing: torch_npu.profiler kernel durations (traces in {TRACE_ROOT}/)")
    print(
        f"{args.pairs} ABBA pairs ({2 * args.pairs} executions per path), {args.settle:.1f}s settle per case",
        flush=True,
    )
    if args.sweep is not None:
        shapes = parse_sweep(args.sweep) if args.sweep else SWEEP_SHAPES
        try:
            measure_sweep(args, shapes)
        finally:
            faulthandler.cancel_dump_traceback_later()
        return
    rows = []
    try:
        shapes = SHAPES
        if args.shape is not None:
            parts = [int(part) for part in args.shape.split("/")]
            if len(parts) != 4:
                raise SystemExit("--shape expects batch/layers/heads/window")
            batch, layers, heads, query_len = parts
            shapes = ((batch, layers, heads, 128, 128, query_len),)
        elif args.heads is not None:
            batch, layers, _, key_dim, value_dim, query_len = SHAPES[0]
            shapes = ((batch, layers, args.heads, key_dim, value_dim, query_len),)
        patterns = (f"accept {args.accept:g}",) if args.accept is not None else PATTERNS
        wanted = args.only.split(",") if args.only else list(DEFAULT_PATHS)
        base, ours = wanted[0], wanted[-1]
        for shape in shapes:
            for pattern in patterns:
                label = f"{shape_label(shape)} {pattern}"
                if args.filter and args.filter not in label:
                    continue
                if args.heads is not None:
                    batch, _, heads, _, _, _ = shape
                    pairs = (batch * heads + 1) // 2
                    print(
                        f"pair plan: tasks={batch * heads} pairs={pairs}",
                        flush=True,
                    )
                stats = measure_case(args, shape, pattern)
                if args.step != "spread":
                    # The table's own columns; the serving estimate keeps both steps.
                    for name in wanted:
                        if f"{name}:{args.step}" in stats:
                            stats[name] = stats[f"{name}:{args.step}"]
                reduction = (stats[base][2] - stats[ours][2]) / stats[base][2] * 100
                estimate = (
                    serving_estimate(stats, shape, pattern, args.block_size)
                    if args.cache_mode == "align" and not args.no_defer
                    else None
                )
                rows.append((shape_label(shape), pattern, stats, reduction, estimate))
                measured = " | ".join(
                    f"{name} verify {stats[name][0]:.2f} µs commit {stats[name][1]:.2f} µs"
                    f" total {stats[name][2]:.2f} µs"
                    for name in wanted
                )
                eager = ""
                if args.cache_mode == "align":
                    positions = (
                        clear_positions(shape[0], args.block_size, shape[5])
                        if args.step == "clear"
                        else align_positions(shape[0], args.block_size)
                        if args.step == "spread"
                        else None
                    )
                    if positions is None:
                        eager_rows = near_rows(shape[0], shape[5], args.block_size)
                    else:
                        mask = boundary_eager_mask(positions, shape[5], args.block_size)
                        eager_rows = int(mask.sum())
                    eager = f" (eager rows {eager_rows}/{shape[0]})"
                    if estimate is not None:
                        eager += (
                            f" | P(defer) {estimate[0]:.3f}, serving {estimate[1]:.2f} µs,"
                            f" no-defer {estimate[2]:.2f} µs"
                        )
                print(f"{label}: {measured}{eager}", flush=True)
    finally:
        torch.npu.synchronize()
        reset_workspace_manager()
        faulthandler.cancel_dump_traceback_later()
    wanted = args.only.split(",") if args.only else list(DEFAULT_PATHS)
    metrics = ("verify / layer", "commit", "total")
    serving = [row for row in rows if row[4] is not None]
    print(
        "| B / L / H / Q | Acceptance |"
        + "".join(f" {name} {metric} |" for metric in metrics for name in wanted)
        + " Total reduction |"
        + (" P(defer) | serving total | serving gain |" if serving else "")
    )
    print("|---|---|" + "---:|" * (3 * len(wanted) + 1 + (3 if serving else 0)))
    for label, pattern, stats, reduction, estimate in rows:
        cells = "".join(f" {stats[name][index]:.2f} |" for index in range(3) for name in wanted)
        cells += f" {reduction:.2f}% |"
        if estimate is not None:
            gain = (estimate[2] - estimate[1]) / estimate[2] * 100
            cells += f" {estimate[0]:.3f} | {estimate[1]:.2f} | {gain:.2f}% |"
        print(f"| {label} | {pattern} |{cells}")


if __name__ == "__main__":
    main()
