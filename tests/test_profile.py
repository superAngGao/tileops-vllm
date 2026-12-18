from unittest import TestCase

from bench.profile_summary import busy, segments


class TestProfile(TestCase):
    def test_overlapping_device_work(self):
        intervals = [(0, 3000), (1000, 1600), (2100, 3500), (3700, 4200)]
        records = [{"start_ns": a, "end_ns": b} for a, b in intervals]
        self.assertEqual(busy(records), 4.0)

    def test_stage_boundaries(self):
        records = [{"name": name} for name in ["before", "op", "after"] * 2]
        self.assertEqual(list(segments(records, "before", "after", 2)), [[{"name": "op"}]] * 2)
        with self.assertRaises(ValueError):
            list(segments(records[:-1], "before", "after", 2))
