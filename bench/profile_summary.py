"""Summarize this pinned H200 graph layout. Reject missing or unfamiliar kernel boundaries."""

import argparse
import json
import statistics
from pathlib import Path


def busy(rows):
    """GPU busy time in microseconds, counting overlap only once."""
    total = 0
    end = rows[0]["start_ns"]
    for row in rows:
        total += max(0, row["end_ns"] - max(end, row["start_ns"]))
        end = max(end, row["end_ns"])
    return total / 1000


def segments(nodes, start, stop, n):
    begins = [i for i, r in enumerate(nodes) if start in r["name"]]
    ends = [i for i, r in enumerate(nodes) if stop in r["name"]]
    if len(begins) != n or len(ends) != n:
        raise ValueError(f"unexpected graph for {start}")
    for a, b, c in zip(begins, ends, begins[1:] + [len(nodes)], strict=True):
        if not a + 1 < b < c:
            raise ValueError("interleaved graph boundaries")
        yield nodes[a + 1 : b]


def embedding_summary(nodes, tiled):
    """E01 is the complete prefix up to the first decoder RMSNorm."""
    expected = ("embedding_kernel",) if tiled else ("direct_copy_kernel_cuda", "indexSelect")
    lookup = nodes[: len(expected)]
    if (
        len(nodes) <= len(expected)
        or "RMSNorm" not in nodes[len(expected)]["name"]
        or any(marker not in row["name"] for marker, row in zip(expected, lookup, strict=True))
    ):
        raise ValueError("unexpected embedding graph prefix")
    return {
        "nodes": len(nodes),
        "span_ms": (max(r["end_ns"] for r in nodes) - nodes[0]["start_ns"]) / 1e6,
        "lookup_nodes": len(lookup),
        "lookup_us": busy(lookup),
    }


def summarize(nodes, tiled):
    data = {
        "nodes": len(nodes),
        "span_ms": (max(r["end_ns"] for r in nodes) - nodes[0]["start_ns"]) / 1e6,
        "busy_ms": busy(nodes) / 1000,
    }
    for name, start, end, count, prefix in (
        ("gqa", "reshape_and_cache_flash", "_fused_sigmoid_gate_mul", 16, "gqa_"),
        ("gdn", "_causal_conv1d_update", "_fused_gdn_gated_rms_norm", 48, "delta_decode"),
    ):
        rows = []
        for group in segments(nodes, start, end, count):
            if tiled:
                core = [r for r in group if r["name"].startswith(prefix)]
                if len(core) != (2 if name == "gqa" else 1):
                    raise ValueError("wrong number of TileOPs nodes")
            else:
                core = group
                marker = "flash" if name == "gqa" else "fused_recurrent_gated_delta_rule"
                if not all(marker in r["name"] for r in core):
                    raise ValueError("unexpected native nodes")
            gather = [r for r in group if "indexSelect" in r["name"]]
            rows.append(
                {
                    "path_us": busy(group),
                    "core_us": busy(core),
                    "gather_us": busy(gather) if gather else 0,
                    "other_us": busy(group) - busy(core),
                    "nodes": len(group),
                }
            )
        data[name] = {key: statistics.mean(x[key] for x in rows) for key in rows[0]}
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("native", type=Path)
    p.add_argument("attention", type=Path)
    p.add_argument("linear", type=Path, nargs="?")
    p.add_argument("--long", action="store_true")
    p.add_argument("--embedding", action="store_true", help="Compare native and E01 traces")
    args = p.parse_args()
    if args.embedding and args.linear:
        p.error("Use exactly two trace directories for --embedding")
    summary = embedding_summary if args.embedding else summarize
    result = {}
    for batch in (1,) if args.long else (1, 4):
        group = {}
        for tag in ("native", "attention", "linear"):
            path = getattr(args, tag)
            if path is None:
                continue
            ids = json.loads((path / f"ids-{batch}.json").read_text())
            if tag == "native":
                ref = ids
            if ids != ref:
                raise ValueError("profiled outputs diverged")
            samples = [
                summary(
                    json.loads((path / f"nodes-{batch}-{step}.json").read_text()),
                    tag == "attention",
                )
                for step in ((0, 4, 11, 18, 25, 30) if args.long else (4, 11, 18, 25, 30))
            ]

            def median(series):
                if isinstance(series[0], dict):
                    return {k: median([s[k] for s in series]) for k in series[0]}
                return round(statistics.median(series), 5)

            key = "embedding" if args.embedding and tag == "attention" else tag
            group[key] = median(samples)
            group[key]["spans_ms"] = [round(s["span_ms"], 5) for s in samples]
        result[batch] = group
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
