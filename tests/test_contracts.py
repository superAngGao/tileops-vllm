import csv
import json
import unittest

from bench.paired import accepted, validate, verify_prefill
from ops.render import ROOT, render


def run_data():
    return {
        "mode": "gdn+gqa+decode",
        "version": "0.35.0",
        "graph": True,
        "coverage": {"calls": {"gdn/y": 4, "gdn/gates/torch.float32": 4, "gqa/prefill": 16}},
        "captured": {
            f"{group}/{size}": n
            for group, n in (("gqa", 16), ("physical", 16), ("decode", 48), ("pooled", 48))
            for size in range(1, 5)
        },
        "bench": {
            str(b): {
                "replays": 31,
                "seconds": [1, 1, 2],
                "tokens_s": 32 * b,
                "ids": [[0] * 32 for _ in range(b)],
            }
            for b in (1, 4)
        },
    }


class Contracts(unittest.TestCase):
    def test_layout_inventory(self):
        contracts = json.loads((ROOT / "contracts.json").read_text(encoding="utf8"))
        with (ROOT / "layout_status.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertCountEqual(
            [(r["id"], r["vllm_hook"], r["tileops"]) for r in rows],
            [(r["id"], r["hook"], r["tileops"]) for r in contracts],
        )
        self.assertTrue(all(r["status"] and r["scope_or_guard"] for r in rows))

    def test_mapping(self):
        self.assertEqual(render(), (ROOT / "README.md").read_text(encoding="utf8"))

    def test_coverage(self):
        validate(run_data(), True)
        for route in ("physical/1", "pooled/4"):
            run = run_data()
            run["captured"][route] -= 1
            with self.assertRaisesRegex(ValueError, "not verified"):
                validate(run, True)

    def test_rounded_gates(self):
        run = run_data()
        run["coverage"]["calls"]["gdn/gates/torch.float32"] -= 1
        with self.assertRaisesRegex(ValueError, "FP32"):
            validate(run, True)

    def test_strict_prefill(self):
        run = run_data()
        run["mode"] = "gdn"
        calls = run["coverage"]["calls"]
        for key in ("y", "state", "gates/torch.float32", "offsets/torch.int32"):
            calls["gdn/" + key] = 96
        verify_prefill(run)
        for key in ("y", "state", "gates/torch.float32", "offsets/torch.int32"):
            calls["gdn/" + key] -= 1
            with self.assertRaisesRegex(ValueError, "int32 offsets"):
                verify_prefill(run)
            calls["gdn/" + key] += 1

    def test_combined_capture(self):
        run = run_data()
        run["mode"] += "+conv"
        for size in range(1, 5):
            for group in ("direct_out", "conv"):
                run["captured"][f"{group}/{size}"] = 48
        validate(run, True)
        run["captured"]["conv/3"] -= 1
        with self.assertRaisesRegex(ValueError, "conv"):
            validate(run, True)

    def test_strict_promotion(self):
        report = {"exact": 8, "bench": {str(b): {"exact": b, "ratio": 1} for b in (1, 4)}}
        self.assertTrue(accepted(report))
        self.assertFalse(accepted(dict(report, exact=7)))
        report["bench"]["4"]["ratio"] = 0.999
        self.assertFalse(accepted(report))

    def test_inconsistent_rate(self):
        run = run_data()
        run["bench"]["4"]["tokens_s"] += 1
        with self.assertRaisesRegex(ValueError, "median"):
            validate(run, True)
