import unittest
from unittest.mock import patch

from bench.compare import check_coverage, compare, paired
from tileops_vllm import register, runtime


class Tests(unittest.TestCase):
    def test_head_is_outside_graph_but_must_execute(self):
        run = {
            "mode": "head",
            "graph": True,
            "bench": {"1": {"replays": 31}, "4": {"replays": 31}},
            "coverage": {"calls": {"head/(248320, 5120)/single": 1}},
        }
        check_coverage(run)
        run["coverage"]["calls"].clear()
        with self.assertRaisesRegex(ValueError, "no calls to head"):
            check_coverage(run)

    def test_common_prefix_only(self):
        a = {"ids": [1, 2, 3], "logp": [-1, -2, -3]}
        b = {"ids": [1, 4, 3], "logp": [-1.5, -3, -5]}
        self.assertEqual(paired(a, b), (1, [0.5]))

    def test_silent_fallback(self):
        with self.assertRaisesRegex(ValueError, "gqa"):
            check_coverage({"mode": "gemm+gqa", "coverage": {"calls": {"gemm/linear": 128}}})

    def test_graph_replay_and_capture(self):
        run = {
            "mode": "gemm",
            "graph": True,
            "bench": {k: {"replays": 31} for k in ["1", "4"]},
            "coverage": {"calls": {"gemm/multi": 1}},
            "captured": {"gemm/1": 128},
        }
        with self.assertRaisesRegex(ValueError, "captured"):
            check_coverage(run)
        run["captured"]["gemm/4"] = 128
        check_coverage(run)
        run["bench"]["4"]["replays"] = 0
        with self.assertRaisesRegex(ValueError, "decode graph"):
            check_coverage(run)

    def test_embedding_requires_all_captures_and_exact_lookup(self):
        run = {
            "mode": "embedding",
            "graph": True,
            "bench": {str(b): {"replays": 31} for b in (1, 4)},
            "captured": {f"embedding/{b}": 1 for b in range(1, 5)},
            "coverage": {
                "calls": {"embedding/multi": 2},
                "samples": {"embedding/multi": {"max_abs": 0}},
            },
        }
        check_coverage(run)
        run["captured"]["embedding/2"] = 0
        with self.assertRaisesRegex(ValueError, "captured"):
            check_coverage(run)
        run["captured"]["embedding/2"] = 1
        run["coverage"]["samples"]["embedding/multi"]["max_abs"] = 0.01
        with self.assertRaisesRegex(ValueError, "exactly"):
            check_coverage(run)

    def test_different_modes(self):
        with self.assertRaises(ValueError):
            compare({"mode": "native", "graph": True}, {"graph": False})

    def test_disabled_outside_supported_vllm(self):
        register.cache_clear()
        with patch("tileops_vllm.version", return_value="0.34.0"):
            self.assertIsNone(register())
        register.cache_clear()

    def test_counters_are_isolated(self):
        runtime.configure("gemm+proj", True)
        self.assertEqual(runtime.active, {"gemm", "proj"})
        runtime.calls["gemm/test"] = 7
        saved = runtime.configure("gemm", False)
        self.assertEqual(saved["calls"], {"gemm/test": 7})
        self.assertFalse(runtime.calls)
        self.assertFalse(runtime.checking)
