from unittest import TestCase

from bench.profile_summary import busy, embedding_summary, segments


class TestProfile(TestCase):
    def test_embedding_rejects_a_hidden_copy(self):
        rows = [
            {"name": name, "start_ns": i * 1000, "end_ns": (i + 1) * 1000}
            for i, name in enumerate(("direct_copy_kernel_cuda", "embedding_kernel", "RMSNorm"))
        ]
        self.assertEqual(embedding_summary(rows[1:], True)["lookup_us"], 1)
        with self.assertRaisesRegex(ValueError, "embedding graph prefix"):
            embedding_summary(rows, True)
        rows[1]["name"] = "indexSelectSmallIndex"
        self.assertEqual(embedding_summary(rows, False)["lookup_us"], 2)

    def test_overlapping_device_work(self):
        intervals = [(0, 3000), (1000, 1600), (2100, 3500), (3700, 4200)]
        records = [{"start_ns": a, "end_ns": b} for a, b in intervals]
        self.assertEqual(busy(records), 4.0)

    def test_stage_boundaries(self):
        records = [{"name": name} for name in ["before", "op", "after"] * 2]
        self.assertEqual(list(segments(records, "before", "after", 2)), [[{"name": "op"}]] * 2)
        with self.assertRaises(ValueError):
            list(segments(records[:-1], "before", "after", 2))
