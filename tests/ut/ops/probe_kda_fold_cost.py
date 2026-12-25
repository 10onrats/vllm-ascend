# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time the KDA fold's vector code in isolation, one task per block.

Every block folds a 128x128 fp32 state window with the production fold
(vlds/vmul/vselr/vmula/vsts) ``--iters`` times. The probe reports the kernel
duration per iteration, which is the fold cost of one task, for each window.
``--variants`` selects the fold bodies to compare: the production ``prod``
body and a constant ``vdup`` in place of the per-(row, position) vselr
broadcast. ``--pure`` drops the GM traffic so only the vector compute remains.

    ASCEND_RT_VISIBLE_DEVICES=3 python tests/ut/ops/probe_kda_fold_cost.py
"""

import argparse
import csv
import os
import re
import sys
import time

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_SCRIPT_DIR, "tilelang")):
    sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry or os.getcwd()) != _SCRIPT_DIR]

import tilelang  # noqa: E402
import tilelang.ascend.language as T  # noqa: E402
import torch  # noqa: E402
import torch_npu  # noqa: E402, F401
from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler  # noqa: E402

import vllm_ascend.ops.tilelang.kimi.kda_recoverssm as kda  # noqa: E402
from vllm_ascend.ops.tilelang.kimi.kda_recoverssm import (  # noqa: E402
    FOLD_ROWS,
    HEAD_DIM,
    SIMT_THREADS,
    _source_function,
)

TRACE_ROOT = "npu_profile_trace"


def _profiler_options() -> dict:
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


def _fold_code(window: int, variant: str) -> str:
    code = kda._make_fold_source(window)
    if variant == "vdup":
        code = re.sub(
            r"vselr\(vspu, \(vector_u32&\)vc\d+, vidx\);",
            "vdup(vspu, (uint32_t)0x3F800000, pg32, MODE_ZEROING);",
            code,
        )
        assert "vselr" not in code
    elif variant != "prod":
        raise ValueError(variant)
    return code


def _make_probe(window: int, variant: str, tasks: int, pure: bool):
    code = _fold_code(window, variant)
    source = _source_function(
        "kda_fold",
        code,
        [
            ("state_fold", "float"),
            ("push_D", "float"),
            ("key_fold", "float"),
            ("correction_fold", "float"),
            ("fold_meta", "int32_t"),
            ("fold_zero", "float"),
        ],
    )

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def fold_probe(State, D, Keys, Corr, iters: T.int32):
        State: T.Tensor((tasks, HEAD_DIM, HEAD_DIM), "float32")  # type: ignore[valid-type]
        D: T.Tensor((HEAD_DIM,), "float32")  # type: ignore[no-redef]
        Keys: T.Tensor((window, HEAD_DIM), "float32")  # type: ignore[no-redef]
        Corr: T.Tensor((window, HEAD_DIM), "float32")  # type: ignore[no-redef]
        with T.Kernel(tasks) as block:
            T.import_source(source)
            state_fold = T.alloc_shared((FOLD_ROWS, HEAD_DIM), "float32")
            push_d = T.alloc_shared((HEAD_DIM,), "float32")
            keys = T.alloc_shared((window, HEAD_DIM), "float32")
            corr = T.alloc_shared((window, HEAD_DIM), "float32")
            meta = T.alloc_shared((4,), "int32")
            zero = T.alloc_shared((HEAD_DIM,), "float32")
            with T.SimtVF(threads=SIMT_THREADS):
                for i in T.Parallel(HEAD_DIM):
                    zero[i] = T.float32(0.0)
            T.copy(D[0:HEAD_DIM], push_d)
            T.copy(Keys[0:window, 0:HEAD_DIM], keys)
            T.copy(Corr[0:window, 0:HEAD_DIM], corr)
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            for it in T.serial(iters):
                for win in T.serial(1 if pure else HEAD_DIM // FOLD_ROWS):
                    row = 0 if pure else win * FOLD_ROWS
                    if not pure:
                        T.copy(State[block, row : row + FOLD_ROWS, 0:HEAD_DIM], state_fold)
                        T.ascend_set_flag("MTE2_V", 1)
                        T.ascend_wait_flag("MTE2_V", 1)
                    meta[0] = window
                    meta[1] = row
                    T.evaluate(
                        T.call_extern(
                            "handle",
                            "kda_fold",
                            T.access_ptr(state_fold, "rw"),
                            T.access_ptr(push_d, "rw"),
                            T.access_ptr(keys, "rw"),
                            T.access_ptr(corr, "rw"),
                            T.access_ptr(meta, "rw"),
                            T.access_ptr(zero, "r"),
                        )
                    )
                    if not pure:
                        T.ascend_set_flag("V_MTE3", 1)
                        T.ascend_wait_flag("V_MTE3", 1)
                        T.copy(state_fold, State[block, row : row + FOLD_ROWS, 0:HEAD_DIM])
                        # The next load into state_fold waits for this writeback.
                        T.ascend_set_flag("MTE3_V", 1)
                        T.ascend_wait_flag("MTE3_V", 1)

    return fold_probe


def _kernel_us(known: set[str]) -> float:
    total, count = 0.0, 0
    for dirpath, _, names in os.walk(TRACE_ROOT):
        if f"_{os.getpid()}_" not in dirpath or "kernel_details.csv" not in names:
            continue
        path = os.path.join(dirpath, "kernel_details.csv")
        if path in known:
            continue
        known.add(path)
        with open(path, newline="", encoding="utf-8") as handle:
            records = list(csv.reader(handle))
        header = [column.strip().lower() for column in records[0]]
        duration_col = next(i for i, column in enumerate(header) if "duration" in column)
        for record in records[1:]:
            if any("fold_probe" in cell for cell in record):
                total += float(record[duration_col])
                count += 1
    if count == 0:
        raise RuntimeError(f"no fold_probe rows under {TRACE_ROOT!r}")
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--iters", type=int, default=32)
    parser.add_argument("--windows", default="1,4,8")
    parser.add_argument("--pure", action="store_true", help="no GM traffic: vector compute only")
    parser.add_argument("--variants", default="prod,vdup")
    args = parser.parse_args()
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    torch.manual_seed(61566)
    tasks, iters = args.tasks, args.iters
    state = torch.randn(tasks, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device=device) * 0.05
    decay = torch.rand(HEAD_DIM, dtype=torch.float32, device=device)
    known: set[str] = set()
    print(f"tasks={tasks} iters={iters}: us per task per fold (128 rows)", flush=True)
    for variant in args.variants.split(","):
        for window in [int(w) for w in args.windows.split(",")]:
            keys = torch.randn(window, HEAD_DIM, dtype=torch.float32, device=device) * 0.1
            corr = torch.randn(window, HEAD_DIM, dtype=torch.float32, device=device) * 0.05
            probe = _make_probe(window, variant, tasks, args.pure)
            started = time.perf_counter()
            probe(state, decay, keys, corr, 2)
            torch.npu.synchronize()
            compile_s = time.perf_counter() - started
            with profile(
                activities=[ProfilerActivity.NPU],
                on_trace_ready=tensorboard_trace_handler(TRACE_ROOT),
                **_profiler_options(),
            ):
                probe(state, decay, keys, corr, iters)
                torch.npu.synchronize()
            per_iter = _kernel_us(known) / iters
            label = variant + (" pure" if args.pure else "")
            print(
                f"window={window} {label}: {per_iter:.3f} us/task "
                f"({per_iter / window * 1000:.0f} ns/position, compile {compile_s:.1f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
