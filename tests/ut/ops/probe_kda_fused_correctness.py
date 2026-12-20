# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical check of the fused TileLang KDA verify against the Triton immediate path.

The two paths cannot share one process, so each one runs alone and dumps every
step's output, checkpoint state and record caches; a third invocation compares
the dumps:

    python tests/ut/ops/probe_kda_fused_correctness.py --label immediate --save /tmp/kda_imm.pt
    python tests/ut/ops/probe_kda_fused_correctness.py --label tilelang --save /tmp/kda_tl.pt
    python tests/ut/ops/probe_kda_fused_correctness.py --compare /tmp/kda_imm.pt /tmp/kda_tl.pt

Deferred semantics: step k's verify folds the records step k-1 deferred, so the
deferred checkpoint after step k matches the immediate checkpoint after step
k-1, and both paths' step k outputs see the same folded state.
"""

import argparse
import importlib.util
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_SCRIPT_DIR, "tilelang")):
    sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry or os.getcwd()) != _SCRIPT_DIR]

import torch  # noqa: E402
import torch_npu  # noqa: E402,F401


def _load_bench():
    path = os.path.join(_SCRIPT_DIR, "bench_kda_tilelang_deferred_vs_immediate.py")
    spec = importlib.util.spec_from_file_location("kda_deferred_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PATTERNS = ("full", "0/full alternating", "mixed ramp", "0/full clustered", "full")


def _snapshot(case):
    steps = []
    for layer in case.layers:
        records = layer.recoverssm_records
        steps.append(
            {
                "out": layer.verify_out.detach().float().cpu().clone(),
                "state": layer.kv_cache[1].detach().float().cpu().clone(),
                "correction": records.correction.detach().float().cpu().clone(),
                "decay": records.decay_cache.detach().float().cpu().clone(),
                "normalized_key": records.normalized_key_cache.detach().float().cpu().clone(),
                "key_gate": records.key_gate.detach().float().cpu().clone(),
            }
        )
    return steps


def run(args):
    bench = _load_bench()
    batch, _, _, _, _, query = args.shape
    torch.npu.set_device(0)
    bench.init_workspace_manager(torch.device("npu", 0))
    case = bench.build_case(args.shape, "full", args.label, 1, True)
    dumps = []
    with bench._defer_all_batches():
        for step in range(args.steps):
            counts = bench.acceptance_counts(PATTERNS[step % len(PATTERNS)], batch, query)
            case.counts.copy_(torch.tensor(counts, dtype=torch.int32, device="npu"))
            case.step(stage_sync=True)
            dumps.append({"counts": counts, "layers": _snapshot(case)})
    torch.save({"label": args.label, "steps": dumps}, args.save)
    replay = case.context.deferred_replay.lens[: case.indices.shape[0]].tolist()
    print(f"saved {len(dumps)} steps to {args.save}; last replay_lens={replay}")
    bench.reset_workspace_manager()


def _accuracy(actual, expected, rtol, atol):
    error = (actual.double() - expected.double()).abs()
    ratio = float((error <= atol + rtol * expected.double().abs()).double().mean())
    return ratio, float(error.max()), int(torch.isnan(actual).sum()), int(torch.isinf(actual).sum())


def compare(args):
    immediate = torch.load(args.compare[0], weights_only=False)
    deferred = torch.load(args.compare[1], weights_only=False)
    failures = 0
    for step, (imm, tl) in enumerate(zip(immediate["steps"], deferred["steps"])):
        # Both paths store bf16 outputs, so allow one bf16 ulp (2**-7 relative)
        # plus a small absolute floor; anything larger is a real state error.
        for name, rtol, atol in (("out", 2**-7, 2**-14), ("correction", 2**-10, 2**-16)):
            ratio, worst, nans, infs = _accuracy(tl["layers"][0][name], imm["layers"][0][name], rtol, atol)
            ok = ratio >= 0.99 and worst <= (1.0 if name == "out" else 0.01) and nans == 0 and infs == 0
            failures += not ok
            print(
                f"step {step} counts={imm['counts']} {name:11s} "
                f"ratio={ratio:.5f} max_abs={worst:.3e} nan={nans} inf={infs} {'ok' if ok else 'FAIL'}"
            )
        if step + 1 < len(deferred["steps"]):
            ratio, worst, nans, infs = _accuracy(
                deferred["steps"][step + 1]["layers"][0]["state"], imm["layers"][0]["state"], 2**-10, 2**-16
            )
            ok = ratio >= 0.99 and worst <= 0.01 and nans == 0 and infs == 0
            failures += not ok
            print(
                f"step {step} state (deferred[{step + 1}] vs immediate[{step}]) "
                f"ratio={ratio:.5f} max_abs={worst:.3e} nan={nans} inf={infs} {'ok' if ok else 'FAIL'}"
            )
    print("RESULT:", "PASS" if failures == 0 else f"FAIL ({failures} checks)")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", default="3/1/96/4", help="B/L/H/K/V/Q with the trailing fields optional")
    parser.add_argument("--label", choices=("immediate", "tilelang"))
    parser.add_argument("--save")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--compare", nargs=2)
    args = parser.parse_args()
    parts = [int(part) for part in args.shape.split("/")]
    args.shape = (parts[0], parts[1], parts[2], 128, 128, parts[3])
    if args.compare:
        sys.exit(compare(args))
    run(args)


if __name__ == "__main__":
    main()
