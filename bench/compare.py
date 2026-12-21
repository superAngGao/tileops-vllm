"""Summarize paired generation results without comparing diverged histories."""

import argparse
import json
from pathlib import Path


def paired(a, b):
    same = 0
    deltas = []
    for t, u, p, q in zip(a["ids"], b["ids"], a["logp"], b["logp"]):
        if t != u:
            break
        same += 1
        deltas.append(abs(p - q))
    return same, deltas


def check_coverage(run):
    mode = run["mode"]
    graph = run.get("graph", False)
    if graph:
        for size in (1, 4):
            if run["bench"][str(size)].get("replays") != 31:
                raise ValueError(f"no verified decode graph for batch {size}")
    if mode in ("native", "off"):
        return
    groups = mode.split("+")
    if mode == "qwen27-text":
        groups = "gemm proj embedding gqa gdn decode conv head".split()
    elif mode == "qwen27":
        # NVIDIA's Qwen3_5RMSNorm is outside the GemmaRMSNorm OOT hook.
        groups = "gemm proj ba embedding silu gated gqa gdn decode conv head".split()
    for group in groups:
        # LogitsProcessor runs after the graph, and GDN prefill runs eagerly.
        if graph and group not in {"gdn", "head"}:
            for size in range(1, 5) if group == "embedding" else (1, 4):
                if not run.get("captured", {}).get(f"{group}/{size}"):
                    raise ValueError(f"{group} was not captured for batch {size}")
        if not graph or group not in {"decode", "conv"}:
            calls = run["coverage"]["calls"]
            if not any(k.startswith(group + "/") and v > 0 for k, v in calls.items()):
                raise ValueError(f"no calls to {group}")
            if group == "embedding":
                samples = run["coverage"].get("samples", {})
                key = "embedding/multi"
                if not calls.get(key) or samples.get(key, {}).get("max_abs") != 0:
                    raise ValueError("embedding lookup was not verified exactly")


def compare(baseline, run):
    if baseline["mode"] != "native" or baseline.get("graph", False) != run.get("graph", False):
        raise ValueError("Use a native reference in the same execution mode")
    check_coverage(baseline)
    check_coverage(run)
    assert baseline["version"] == run["version"]
    assert len(baseline["chat"]) == len(run["chat"]) == 8
    changes = []
    deltas = []
    for n, (a, b) in enumerate(zip(baseline["chat"], run["chat"], strict=True), 1):
        assert a["input_ids"] == b["input_ids"] and a["prompt"] == b["prompt"]
        prefix, diff = paired(a, b)
        deltas.extend(diff)
        if a["ids"] != b["ids"]:
            changes.append(
                {"prompt": n, "position": prefix + 1, "original": a["text"], "plugin": b["text"]}
            )
    paired_bench = {}
    for batch in ["1", "4"]:
        a, b = baseline["bench"][batch], run["bench"][batch]
        assert len(a["ids"]) == len(b["ids"]) == int(batch)
        paired_bench[batch] = {
            "exact": sum(x == y for x, y in zip(a["ids"], b["ids"])),
            "original_ms": a["median_ms"],
            "plugin_ms": b["median_ms"],
            "original_tps": a["tokens_s"],
            "plugin_tps": b["tokens_s"],
            "ratio": b["tokens_s"] / a["tokens_s"],
        }
    return {
        "mode": run["mode"],
        "graph": run.get("graph", False),
        "captured": run.get("captured", {}),
        "exact": 8 - len(changes),
        "changed": changes,
        "paired": len(deltas),
        "max_logp_delta": max(deltas, default=None),
        "bench": paired_bench,
        "calls": run.get("coverage", {}).get("calls", {}),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("native", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    args = p.parse_args()
    base = json.loads(args.native.read_text(encoding="utf8"))
    results = [compare(base, json.loads(f.read_text(encoding="utf8"))) for f in args.runs]
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
