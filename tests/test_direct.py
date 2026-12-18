import unittest

from bench.direct_summary import layer


def trace(*names):
    return [
        {"name": name, "start_ns": n * 1000, "end_ns": n * 1000 + 1000}
        for n, name in enumerate(names)
    ]


class DirectTest(unittest.TestCase):
    def test_direct_has_no_gather(self):
        body = trace(
            "direct_copy_kernel_cuda",
            "direct_copy_kernel_cuda",
            "gqa_main",
            "gqa_reduce",
            "memcpy32_post",
        )
        times = layer(body, "direct")
        self.assertEqual(times, {"path": 5, "layout": 2, "attention": 2, "output": 1, "other": 3})
        with self.assertRaises(ValueError):
            layer(body, "old")

    def test_reject_staged_in_direct_run(self):
        staged = trace(
            "clamp_scalar",
            "indexSelect",
            "arange_cuda",
            "direct_copy_kernel_cuda",
            "direct_copy_kernel_cuda",
            "gqa_main",
            "gqa_reduce",
            "memcpy32_post",
        )
        self.assertEqual(layer(staged, "old")["gather"], 1)
        with self.assertRaises(ValueError):
            layer(staged, "direct")

    def test_native_boundaries(self):
        self.assertEqual(layer(trace("flash_fwd", "flash_combine"), "native")["path"], 2)
        with self.assertRaises(ValueError):
            layer(trace("flash_fwd", "indexSelect"), "native")
