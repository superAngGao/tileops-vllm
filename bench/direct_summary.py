"""Compare native, staged and direct GQA. Summarize CUPTI only after timing."""

import argparse
import json
import statistics
from pathlib import Path

from bench.compare import compare
from bench.profile_summary import busy, segments


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def classify(name):
    for key, marker in [
        ("attention", "gqa_"),
        ("gather", "indexSelect"),
        ("clamp", "clamp_scalar"),
        ("local_table", "arange_cuda"),
        ("layout", "direct_copy_kernel_cuda"),
        ("output", "memcpy"),
        ("attention", "flash"),
    ]:
        if marker in name:
            return key
    raise ValueError(f"Unknown kernel {name}")


def layer(group, kind):
    times = {"path": busy(group)}
    kinds = [classify(r["name"]) for r in group]
    if kind == "native":
        if set(kinds) != {"attention"}:
            raise ValueError(kinds)
    else:
        before = ["clamp", "gather", "local_table"] if kind == "old" else []
        if kinds != before + ["layout", "layout", "attention", "attention", "output"]:
            raise ValueError(f"Unexpected {kind} trace {kinds}")
    for label in sorted(set(kinds)):
        times[label] = busy([r for r, k in zip(group, kinds, strict=True) if k == label])
    times["other"] = times["path"] - times["attention"]
    return times


def profile(path, b, kind, bench):
    if read(path / f"ids-{b}.json") != bench["ids"]:
        raise ValueError("Profile replay and unprofiled output differ")
    steps = []
    for i in (4, 11, 18, 25, 30):
        nodes = read(path / f"nodes-{b}-{i}.json")
        layers = [
            layer(g, kind)
            for g in segments(nodes, "reshape_and_cache_flash", "_fused_sigmoid_gate_mul", 16)
        ]
        steps.append({k: statistics.mean(row[k] for row in layers) for k in layers[0]})
    return {
        "median_us": {k: statistics.median(step[k] for step in steps) for k in steps[0]},
        "per_replay_us": steps,
    }


def summarize(base, path, kind):
    candidate = read(path / ("native.json" if kind == "native" else "gqa.json"))
    result = compare(base, candidate)
    result["samples"] = candidate.get("coverage", {}).get("samples", {})
    for b in ("1", "4"):
        row = candidate["bench"][b]
        result["bench"][b]["seconds"] = row["seconds"]
        result["bench"][b]["replays"] = row["replays"]
        result["bench"][b]["gqa"] = profile(path, b, kind, row)
    return result


def main():
    parser = argparse.ArgumentParser()
    for key in ("native", "old", "direct"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--start", type=Path, help="Unprofiled initial native reference")
    parser.add_argument("--small", type=Path, help="Direct run with a smaller physical pool")
    args = parser.parse_args()
    base = read((args.start or args.native) / "native.json")
    result = {k: summarize(base, getattr(args, k), k) for k in ("native", "old", "direct")}
    result["reference_seconds"] = {b: data["seconds"] for b, data in base["bench"].items()}
    if args.small:
        result["small"] = summarize(base, args.small, "direct")
    for kind in ("direct", "small"):
        if kind not in result:
            continue
        for b, row in result[kind]["bench"].items():
            row["ratio_to_old"] = row["plugin_tps"] / result["old"]["bench"][b]["plugin_tps"]
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
