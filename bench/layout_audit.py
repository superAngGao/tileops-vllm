"""Audit the archived e723db1 graph layout. Run with python -m bench.layout_audit."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from bench.profile_summary import busy, segments

STEPS = (4, 11, 18, 25, 30)


def decode(group, batch):
    # This is an ordered signature for the original adapter only. Do not apply
    # positional attribution to a different graph or a missing kernel.
    copies = 0 if batch == 1 else 5
    expected = (
        ["indexSelect", "direct_copy_kernel_cuda"]
        + ["direct_copy_kernel_cuda"] * copies
        + [
            "delta_decode",
            "compare_scalar",
            "where_kernel",
            "FillFunctor",
            "where_kernel",
            "scatter_states_kernel",
            "memcpy",
        ]
    )
    if len(group) != len(expected) or any(
        key not in event["name"] for key, event in zip(expected, group, strict=True)
    ):
        raise ValueError(f"Unrecognized GDN decode graph for B{batch}")
    return {
        "gather": busy(group[:1]),
        "mask_state": busy([group[-5]]),
        "scatter": busy([group[-2]]),
        "state_total": busy([group[0], group[-5], group[-2]]),
        "cast": busy([group[1]]),
        "token_packing": busy(group[2:-7]) if copies else 0,
        # Keep the last copy separate from the predicate, fill and output where.
        "padding_and_output_mask": busy([group[-6], group[-4], group[-3]]),
        "output_copy": busy(group[-1:]),
        "mask_and_output": busy([group[-6], group[-4], group[-3], group[-1]]),
        "core": busy([group[-7]]),
        "other": busy(group) - busy([group[-7]]),
        "total": busy(group),
    }


def graph_counts(nodes):
    return {
        k: sum(k in node["name"] for node in nodes)
        for k in (
            "direct_copy_kernel_cuda",
            "memcpy",
            "indexSelect",
            "_gemv_row_main_kernel",
            "_gemm_swap_ab_main_kernel",
            "_fused_qk_rmsnorm_rope_gate",
            "_fused_gdn_gated_rms_norm",
            "reshape_and_cache_flash",
            "_causal_conv1d_update",
        )
    }


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def audit(native, attention, linear, batch):
    ids = read(native / f"ids-{batch}.json")
    steps = []
    counts = {}
    for label, path in (("native", native), ("linear", linear), ("attention", attention)):
        if read(path / f"ids-{batch}.json") != ids:
            raise ValueError("Profile outputs differ")
        for i in STEPS:
            nodes = read(path / f"nodes-{batch}-{i}.json")
            if label != "attention":
                current = graph_counts(nodes)
                if counts.setdefault(label, current) != current:
                    raise ValueError("Node counts changed across replays")
                continue
            groups = segments(nodes, "_causal_conv1d_update", "_fused_gdn_gated_rms_norm", 48)
            rows = [decode(g, batch) for g in groups]
            steps.append({k: round(mean(r[k] for r in rows), 6) for k in rows[0]})
    return {
        "median_us": {k: median(row[k] for row in steps) for k in steps[0]},
        "per_replay_us": steps,
        "graph_counts": counts,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("native", "attention", "linear"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(json.dumps({b: audit(**vars(args), batch=b) for b in (1, 4)}, indent=2))
