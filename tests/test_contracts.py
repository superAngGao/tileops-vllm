import unittest

from bench.paired import validate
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

    def test_inconsistent_rate(self):
        run = run_data()
        run["bench"]["4"]["tokens_s"] += 1
        with self.assertRaisesRegex(ValueError, "median"):
            validate(run, True)
