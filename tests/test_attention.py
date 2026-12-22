"""Exercise the adapter with real tensor views, without loading a model."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch") and find_spec("vllm"), "requires torch and vLLM")
class TestAttention(unittest.TestCase):
    def setUp(self):
        import torch

        from tileops_vllm.adapters import attention as attn

        self.torch = torch
        self.attn = attn
        self.impl = object.__new__(attn.TileAttention)
        self.impl.attn_type = attn.AttentionType.DECODER
        self.impl.dcp_world_size = 1
        self.impl.sliding_window = (-1, -1)
        self.impl.logits_soft_cap = 0
        self.impl.alibi_slopes = self.impl.sinks = None
        self.impl.num_heads, self.impl.num_kv_heads, self.impl.head_size = 24, 4, 256
        self.impl.scale = 0.0625
        self.meta = SimpleNamespace(
            causal=True,
            mm_prefix_query_range_tensor=None,
            num_actual_tokens=2,
            block_table=torch.tensor([[5, 1], [3, -1]], dtype=torch.int32),
            seq_lens=torch.tensor([17, 8], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        )
        self.q = torch.zeros(4, 24, 256, dtype=torch.bfloat16)
        self.out = torch.zeros_like(self.q)
        self.enterContext(torch.inference_mode())
        self.enterContext(patch.object(attn.runtime.QwenRoutes, "_tile_profile", {"gqa"}))
        self.native = self.enterContext(patch.object(attn.FlashAttentionImpl, "forward"))
        self.reader = self.enterContext(patch.object(attn, "reader"))
        self.reader.return_value.return_value = torch.ones_like(self.q[:2])

    def run_attention(self, cache):
        return self.impl.forward(None, self.q, None, None, cache, self.meta, self.out)

    def test_physical_pages_and_output_tail(self):
        torch = self.torch
        for pitch in (16, 24):
            with self.subTest(pitch=pitch):
                pages = torch.empty(6, pitch, 4, 512, dtype=torch.bfloat16)
                cache = pages[:, :16].transpose(1, 2)
                self.assertIs(self.run_attention(cache), self.out)
                q, k, v, table, lengths, starts = self.reader.return_value.call_args.args
                self.assertEqual(q.shape, (2, 24, 256))
                for view, offset in ((k, 0), (v, 256)):
                    self.assertEqual(view.shape, (6, 16, 4, 256))
                    self.assertEqual(view.stride(), pages.stride())
                    self.assertEqual(view.data_ptr(), pages.data_ptr() + offset * 2)
                self.assertIs(table, self.meta.block_table)
                self.assertEqual(table.tolist(), [[5, 1], [3, -1]])
                self.assertIs(lengths, self.meta.seq_lens)
                self.assertIs(starts, self.meta.query_start_loc)
                self.assertTrue(self.out[:2].eq(1).all())
                self.assertTrue(self.out[2:].eq(0).all())
                self.native.assert_not_called()

    def test_fallback_before_read(self):
        torch = self.torch
        pages = torch.empty(6, 16, 4, 512, dtype=torch.bfloat16)
        offset = torch.empty(pages.numel() + 1, dtype=pages.dtype)[1:].view_as(pages)
        for cache in (pages.transpose(1, 2).contiguous(), offset.transpose(1, 2)):
            self.assertIs(self.run_attention(cache), self.native.return_value)
            self.assertIs(self.native.call_args.args[4], cache)
        self.assertEqual(self.native.call_count, 2)
        self.reader.assert_not_called()
