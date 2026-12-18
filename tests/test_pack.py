"""Check a ragged two-page block table against vLLM's strided cache layout."""

import unittest

try:
    import torch
    import triton  # noqa: F401
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA and Triton required")
class TestPack(unittest.TestCase):
    def test_remap_and_padding(self):
        from tileops_vllm.pack import pack

        for page in (65, 832):
            # A nontrivial page stride and offset expose incorrect flattening.
            raw = torch.randn(9, 4, page + 3, 512, device="cuda", dtype=torch.bfloat16)
            pool = raw[1:, :, :page, :]
            table = torch.tensor([4, 3, 1, 7, 6, 0], dtype=torch.int32, device="cuda")
            lengths = torch.tensor([page + 7, page, 0], dtype=torch.int32, device="cuda")
            k, v = pack(pool, table, lengths, 2)
            positions = torch.arange(page * 2, device="cuda")
            valid = (positions[None, :] < lengths[:, None]).view(-1, page, 1, 1)
            expected = pool.index_select(0, table).transpose(1, 2)
            expected = torch.where(valid, expected, 0.0)
            self.assertTrue(torch.equal(k, expected[:, :, :, :256]))
            self.assertTrue(torch.equal(v, expected[:, :, :, 256:]))
