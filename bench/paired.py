"""Compare paired CUDA graph runs and reject silent fallback to the staging paths."""

import argparse
import json
import math
import statistics
from pathlib import Path

from bench.compare import check_coverage, compare


def validate(run, patched=False):
    check_coverage(run)
    if run["version"] != "0.35.0" or not run["graph"]:
        raise ValueError("Expected vLLM 0.35.0 CUDA graph")
    for size in (1, 4):
        bench = run["bench"][str(size)]
        if not all(math.isfinite(t) and t > 0 for t in bench["seconds"]):
            raise ValueError("invalid timing")
        rate = 32 * size / statistics.median(bench["seconds"])
        if not math.isclose(rate, bench["tokens_s"]):
            raise ValueError("inconsistent median")
        if not all(len(ids) == 32 for ids in bench["ids"]):
            raise ValueError("invalid output length")
    if not patched:
        return
    groups = set(run["mode"].split("+"))
    for group, route in (("decode", "pooled"), ("gqa", "physical")):
        if group not in groups:
            continue
        captures = run["captured"]
        for size in range(1, 5):
            count = captures.get(f"{group}/{size}", 0)
            if not count or captures.get(f"{route}/{size}") != count:
                raise ValueError(f"{route} not verified for B{size}")
    if "conv" in groups:
        for size in range(1, 5):
            hits = run["captured"].get(f"decode/{size}", 0)
            for name in ("conv", "direct_out"):
                if not hits or run["captured"].get(f"{name}/{size}") != hits:
                    raise ValueError(f"{name} not verified for B{size}")
    if "gdn" in groups:
        calls = run["coverage"]["calls"]
        if not calls.get("gdn/y") or calls.get("gdn/gates/torch.float32") != calls["gdn/y"]:
            raise ValueError("FP32 prefill gates not verified")


def verify_prefill(run):
    """Reject partial coverage when qualifying a new packed prefill build."""
    if "gdn" not in run["mode"].split("+"):
        return
    calls = run["coverage"]["calls"]
    counts = [
        calls.get("gdn/" + key, 0)
        for key in ("y", "state", "gates/torch.float32", "offsets/torch.int32")
    ]
    # Two batches of chat prompts each traverse the 48 linear attention blocks.
    if counts != [96] * 4:
        raise ValueError(f"Expected 96 packed FP32 calls with native int32 offsets, saw {counts}")


def paired(native, run, old=None, patched=True):
    validate(native)
    validate(run, patched)
    data = compare(native, run)
    if old is not None:
        validate(old)
        if set(run["mode"].split("+")) != set(old["mode"].split("+")):
            raise ValueError("Different groups in original and patched adapters")
        previous = compare(native, old)
        for size, row in data["bench"].items():
            row["vs_adapter"] = row["plugin_tps"] / previous["bench"][size]["plugin_tps"]
    data["samples"] = run.get("coverage", {}).get("samples", {})
    return data


def accepted(result):
    """Conservative promotion check for a matched pair, with no speed tolerance."""
    return result["exact"] == 8 and all(
        row["exact"] == int(batch) and row["ratio"] >= 1 and row.get("vs_adapter", 1) >= 1
        for batch, row in result["bench"].items()
    )


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("native", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--old", type=Path)
    p.add_argument(
        "--strict", action="store_true", help="Fail on any token mismatch or throughput drop"
    )
    args = p.parse_args()
    run = read(args.candidate)
    result = paired(read(args.native), run, read(args.old) if args.old else None)
    if args.strict:
        verify_prefill(run)
    result["accepted"] = accepted(result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.strict and not result["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
