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
    if "gdn" in groups:
        calls = run["coverage"]["calls"]
        if not calls.get("gdn/y") or calls.get("gdn/gates/torch.float32") != calls["gdn/y"]:
            raise ValueError("FP32 prefill gates not verified")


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


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("native", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--old", type=Path)
    args = p.parse_args()
    result = paired(read(args.native), read(args.candidate), read(args.old) if args.old else None)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
