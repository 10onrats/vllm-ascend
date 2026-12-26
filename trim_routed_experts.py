#!/usr/bin/env python3
"""Temporary helper: shrink a MoE checkpoint to its first N routed experts per layer.

Only tensors that carry a routed-expert axis are touched. Fused ``mlp.experts.*``
tensors (weight plus scales/biases) are sliced along that axis, HF-style
``mlp.experts.<id>.*`` tensors beyond N are dropped, and the router ``mlp.gate.*``
is sliced the same way. Attention, shared experts, norms, rotation and
cache-scale tensors are copied byte for byte, so the attention path under test
stays identical to production. The output is only fit for functional tests.

Examples:
    python trim_routed_experts.py --src /data/kimik3-w4a8c8 --dst /data/kimik3-e8 --num-experts 8
    python trim_routed_experts.py --src /data/kimik3-w4a8c8 --dst /data/kimik3 --num-experts 128 256
    python trim_routed_experts.py --src /data/kimik3-w4a8c8 --dst /tmp/x --num-experts 8 --dry-run

With several --num-experts values the outputs go to <dst>/e<N>. Delete this file
before merging.
"""

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

EXPERT_COUNT_KEYS = ("num_experts", "n_routed_experts", "num_local_experts", "n_experts")
TOPK_KEYS = ("num_experts_per_token", "num_experts_per_tok")
EXPERT_MARKER = ".experts."
GATE_MARKER = ".gate."
SIZE_KEYS = ("hidden_size", "moe_intermediate_size", "intermediate_size", "routed_expert_hidden_size")
INDEX_SUFFIX = ".safetensors.index.json"
DTYPE_BYTES = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E4M3FN": 1,
}


def prod(values):
    result = 1
    for value in values:
        result *= value
    return result


def iter_expert_counts(node, path=()):
    """Yield (path, value) for every expert-count key in a nested config."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in EXPERT_COUNT_KEYS and isinstance(value, int) and value > 0:
                yield (*path, key), value
            else:
                yield from iter_expert_counts(value, (*path, key))
    elif isinstance(node, list):
        for idx, value in enumerate(node):
            yield from iter_expert_counts(value, (*path, idx))


def collect_known_sizes(node):
    """Collect plausible per-expert row counts from the config."""
    sizes = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key in SIZE_KEYS and isinstance(value, int) and value > 1:
                sizes.update((value, 2 * value))
            else:
                sizes |= collect_known_sizes(value)
    elif isinstance(node, list):
        for value in node:
            sizes |= collect_known_sizes(value)
    return sizes


def parse_hf_expert_id(name):
    """Return the expert id of an HF-style ``...experts.<id>.`` tensor name."""
    marker = EXPERT_MARKER
    start = name.find(marker)
    if start < 0:
        return None
    expert_id = name[start + len(marker) :].split(".", 1)[0]
    return int(expert_id) if expert_id.isdigit() else None


def locate_expert_axis(shape, num_experts, known_sizes):
    """Return (axis, rows_per_expert) of the routed-expert axis, or None.

    Fused tensors normally expose the expert count directly. Some quantized
    checkpoints flatten ``experts * rows`` into one axis; that is accepted only
    when ``rows`` is a known per-expert row count from the config.
    """
    axes = [axis for axis, size in enumerate(shape) if size == num_experts]
    if len(axes) == 1:
        return axes[0], 1
    if len(axes) > 1:
        raise ValueError(f"ambiguous expert axis: shape={shape} matches num_experts={num_experts} twice")
    flattened = []
    for axis in {0, len(shape) - 1}:
        if shape and shape[axis] > num_experts and shape[axis] % num_experts == 0:
            rows = shape[axis] // num_experts
            if rows in known_sizes:
                flattened.append((axis, rows))
    return flattened[0] if len(flattened) == 1 else None


def plan_tensor(name, shape, num_experts, keep, known_sizes):
    """Return ("keep"|"drop"|"slice", payload) for one tensor."""
    if EXPERT_MARKER in name:
        expert_id = parse_hf_expert_id(name)
        if expert_id is not None:
            return ("keep" if expert_id < keep else "drop"), None
        return plan_fused_tensor(name, shape, num_experts, keep, known_sizes, required=True)
    if GATE_MARKER in name:
        # shared_experts.gate_proj carries no expert axis and is left alone by
        # the shape check; a real router gate always exposes num_experts.
        return plan_fused_tensor(name, shape, num_experts, keep, known_sizes, required=False)
    return "keep", None


def plan_fused_tensor(name, shape, num_experts, keep, known_sizes, required):
    """Slice a fused expert axis, or keep the tensor when it has none."""
    if prod(shape) == 1:
        # Per-tensor dequant scales carry no expert axis.
        return "keep", None
    located = locate_expert_axis(shape, num_experts, known_sizes)
    if located is None:
        if required:
            raise ValueError(
                f"cannot find the routed-expert axis in {name} with shape {shape}; expected an axis of size "
                f"{num_experts}, or experts*rows with rows in {sorted(known_sizes)}"
            )
        return "keep", None
    axis, rows = located
    return "slice", (axis, keep * rows)


def slice_tensor(tensor, axis, size):
    index = [slice(None)] * tensor.dim()
    index[axis] = slice(0, size)
    return tensor[tuple(index)].contiguous()


def update_config(config, num_experts, keep):
    """Rewrite the routed-expert count (and clamp top-k) in place; return the changes."""
    matches = [path for path, value in iter_expert_counts(config) if value == num_experts]
    if not matches:
        raise ValueError(f"config.json has no expert count equal to {num_experts}; keys checked: {EXPERT_COUNT_KEYS}")
    path = matches[0]
    if len(matches) > 1:
        print(f"warning: several expert counts equal {num_experts}; updating only {'.'.join(map(str, path))}")
    section = config
    for key in path[:-1]:
        section = section[key]
    section[path[-1]] = keep
    notes = [f"{'.'.join(map(str, path))}: {num_experts} -> {keep}"]
    for key in TOPK_KEYS:
        if isinstance(section.get(key), int) and section[key] > keep:
            notes.append(f"{key}: {section[key]} -> {keep}")
            section[key] = keep
    return notes


def read_shard_header(src_file):
    """Return (metadata, {name: (shape, dtype_bytes)}) from a shard without loading it."""
    with safe_open(src_file, framework="pt", device="cpu") as handle:
        header = {}
        for name in handle.keys():
            view = handle.get_slice(name)
            header[name] = (tuple(view.get_shape()), DTYPE_BYTES.get(view.get_dtype(), 0))
        return handle.metadata(), header


def plan_shard(header, num_experts, keep, known_sizes):
    """Return ({name: plan}, per-(action, suffix) counts, slice examples)."""
    plans = {name: plan_tensor(name, shape, num_experts, keep, known_sizes) for name, (shape, _) in header.items()}
    counts = defaultdict(int)
    examples = {}
    for name, (action, payload) in plans.items():
        counts[(action, name.split(".")[-1])] += 1
        if action == "slice" and len(examples) < 6:
            shape = header[name][0]
            axis, size = payload
            examples[name] = (shape, shape[:axis] + (size,) + shape[axis + 1 :])
    return plans, counts, examples


def planned_bytes(header, plans):
    """Return the bytes a shard occupies after its plans are applied."""
    total = 0
    for name, (shape, nbytes) in header.items():
        action, payload = plans[name]
        if action == "drop":
            continue
        if action == "slice":
            axis, size = payload
            shape = shape[:axis] + (size,) + shape[axis + 1 :]
        total += prod(shape) * nbytes
    return total


def copy_other_files(src, dst_dir, shard_names):
    """Copy every non-weight file, keeping auxiliary safetensors such as the QuaRot rotation map."""
    for path in sorted(src.rglob("*")):
        if (
            not path.is_file()
            or path.name in shard_names
            or path.name.endswith(INDEX_SUFFIX)
            or path.name == "config.json"
        ):
            # config.json carries the rewritten expert count and is written separately;
            # shard_names holds only the checkpoint shards named in the index.
            continue
        target = dst_dir / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def find_index(src):
    """Return the checkpoint's safetensors index, whatever prefix it uses."""
    candidates = sorted(src.glob(f"*{INDEX_SUFFIX}"))
    return candidates[0] if candidates else None


def write_shard(src_file, dst_file, plans, metadata):
    """Load one shard, apply the plans and save it; return {name: nbytes} kept."""
    tensors = load_file(str(src_file))
    output = {}
    kept = {}
    for name, tensor in tensors.items():
        action, payload = plans[name]
        if action == "drop":
            continue
        if action == "slice":
            tensor = slice_tensor(tensor, *payload)
        output[name] = tensor
        kept[name] = tensor.numel() * tensor.element_size()
    if not output:
        return {}
    save_file(output, str(dst_file), metadata=metadata)
    return kept


def trim(src, dst, keep, dry_run):
    """Plan every shard first, then write the trimmed checkpoint; return a printable summary."""
    with (src / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    counts_in_config = [value for _, value in iter_expert_counts(config)]
    if not counts_in_config:
        raise ValueError(f"config.json has no routed-expert count; keys checked: {EXPERT_COUNT_KEYS}")
    num_experts = counts_in_config[0]
    if not 0 < keep <= num_experts:
        raise ValueError(f"--num-experts must be in [1, {num_experts}] (source has {num_experts} experts)")
    known_sizes = collect_known_sizes(config)
    notes = update_config(config, num_experts, keep)

    index_path = find_index(src)
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path is not None else None
    if index is None:
        by_file = {path.name: None for path in sorted(src.glob("*.safetensors"))}
    else:
        by_file = defaultdict(list)
        for name, file_name in index["weight_map"].items():
            by_file[file_name].append(name)
        by_file = dict(by_file)
    if not by_file:
        raise ValueError(f"no .safetensors shards found in {src}")

    # Plan from the safetensors headers alone so an unknown layout fails before anything is written.
    total_counts = defaultdict(int)
    examples = {}
    old_bytes = new_bytes = 0
    headers = {}
    for file_name, names in by_file.items():
        metadata, header = read_shard_header(src / file_name)
        headers[file_name] = (metadata, header)
        if names is not None and set(names) != set(header):
            raise ValueError(f"{file_name}: index and shard disagree on tensor names")
        plans, counts, shard_examples = plan_shard(header, num_experts, keep, known_sizes)
        by_file[file_name] = plans
        for key, value in counts.items():
            total_counts[key] += value
        for name, example in shard_examples.items():
            examples.setdefault(f"{file_name}:{name}", example)
        old_bytes += sum(prod(shape) * nbytes for shape, nbytes in header.values())
        new_bytes += planned_bytes(header, plans)
    if not dry_run:
        weight_map = write_output(src, dst, config, index, by_file, headers)
        if index is not None:
            index["weight_map"] = weight_map
            index.setdefault("metadata", {})["total_size"] = new_bytes
            with (dst / index_path.name).open("w", encoding="utf-8") as handle:
                json.dump(index, handle, indent=2)
                handle.write("\n")

    lines = [f"routed experts: {num_experts} -> {keep}", *(f"config: {note}" for note in notes)]
    for (action, suffix), count in sorted(total_counts.items()):
        lines.append(f"{action:5s} {suffix}: {count}")
    lines.extend(f"slice {name}: {old} -> {new}" for name, (old, new) in examples.items())
    lines.append(f"weights: {old_bytes / 2**30:.2f} GiB -> {new_bytes / 2**30:.2f} GiB")
    lines.append("plan only, nothing written" if dry_run else f"written to {dst}")
    return "\n".join(lines)


def write_output(src, dst, config, index, plans_by_file, headers):
    """Create ``dst`` and write the config, loose files and every planned shard."""
    dst.mkdir(parents=True, exist_ok=False)
    with (dst / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    copy_other_files(src, dst, set(plans_by_file))
    weight_map = {}
    for file_name, plans in plans_by_file.items():
        metadata, _ = headers[file_name]
        kept = write_shard(src / file_name, dst / file_name, plans, metadata)
        weight_map.update({name: file_name for name in kept})
    return weight_map


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="source checkpoint directory")
    parser.add_argument("--dst", type=Path, required=True, help="output directory (or parent for several sizes)")
    parser.add_argument("--num-experts", type=int, nargs="+", default=[8], help="routed experts to keep per layer")
    parser.add_argument("--dry-run", action="store_true", help="print the plan without writing anything")
    args = parser.parse_args()
    try:
        for keep in args.num_experts:
            dst = args.dst if len(args.num_experts) == 1 else args.dst / f"e{keep}"
            print(f"== {args.src} -> {dst} ({keep} experts)")
            print(trim(args.src, dst, keep, args.dry_run))
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
