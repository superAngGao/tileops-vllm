"""Summarize two paired PR 3417 runs from the pinned direct adapter and one legacy sample."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from bench.compare import compare
from bench.profile_summary import busy, segments

STEPS = (4, 11, 18, 25, 30)


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def profile(path, batch, run):
    sample = run["bench"][batch]
    if sample["ids"] != read(path / f"ids-{batch}.json"):
        raise ValueError("Trace replay produced different output")
    tiled = run["mode"] == "gqa"
    rows = []
    for i in STEPS:
        nodes = read(path / f"nodes-{batch}-{i}.json")
        layers = list(segments(nodes, "reshape_and_cache_flash", "_fused_sigmoid_gate_mul", 16))
        for group in layers:
            names = [r["name"] for r in group]
            if tiled:
                valid = (
                    len(names) == 3
                    and all(n.startswith("gqa_") for n in names[:2])
                    and names[-1] == "memcpy32_post"
                )
            else:
                valid = len(names) == 2 and all("flash" in n.lower() for n in names)
            if not valid:
                raise ValueError(f"Unexpected read path {names}")
        rows.append(
            {
                "graph_span_ms": (max(r["end_ns"] for r in nodes) - nodes[0]["start_ns"]) / 1e6,
                "read_us": mean(busy(g) for g in layers),
                "core_us": mean(busy(g[:2]) for g in layers),
                "output_us": mean(busy(g[2:]) for g in layers) if tiled else 0,
            }
        )
    return {
        "seconds": sample["seconds"],
        "graph_replays": sample["replays"],
        "median": {k: round(median(row[k] for row in rows), 5) for k in rows[0]},
        "span_ms_by_replay": [round(row["graph_span_ms"], 5) for row in rows],
        "read_us_by_replay": [round(row["read_us"], 5) for row in rows],
        "first_layer": [r["name"] if tiled else "native_FA" for r in layers[0]],
    }


def pair(root, tag):
    result = {}
    runs = {}
    for mode, path in (("native", root / (tag + "ref")), ("gqa", root / tag)):
        run = runs[mode] = read(path / f"{mode}.json")
        if run["mode"] != mode or not run["graph"] or run["blocks"] != 128:
            raise ValueError("Expected graph capture and a 128-block pool")
        result[mode] = {b: profile(path, b, run) for b in ("1", "4")}
    result["comparison"] = compare(runs["native"], runs["gqa"])
    if result["comparison"]["changed"]:
        raise ValueError("Greedy chat outputs changed")
    samples = runs["gqa"]["coverage"]["samples"]
    cache = samples["gqa/cache"]
    cache["logical_kv_bytes"] = cache.pop("packed_bytes")
    result["samples"] = samples
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Parent of verify3417[ref] and reverse3417[ref]")
    parser.add_argument("--legacy", type=Path, help="Optional historical five-group run JSON")
    args = parser.parse_args()
    result = {
        "configuration": {
            "plugin": "5ec03b1d5738fa65e53e269177b7464b2518e350",
            "tileops": "cc216b740696a6d5c111b87dc50c2a73982b59ee",
            "vllm": "0.35.0",
            "model": "Qwen3.8-27B BF16 TP1",
            "gpu": "H200",
            "block_size": 832,
            "blocks": 128,
            "graph": "FULL_DECODE_ONLY",
            "input": 128,
            "output": 32,
            "warmups": 2,
            "replay_numbers": [i + 1 for i in STEPS],
        },
        "gqa_then_native": pair(args.root, "verify3417"),
        "native_then_gqa": pair(args.root, "reverse3417"),
    }
    if args.legacy:
        old = read(args.legacy)
        result["legacy_run"] = {
            "mode": old["mode"],
            "provenance": "Earlier mixed experiment, exact patch hash unavailable. Not PR 3417.",
            "prefill_sample": old["coverage"]["samples"]["gqa/prefill"],
        }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
