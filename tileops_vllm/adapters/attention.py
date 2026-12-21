"""Experimental BF16 paged attention read. Cache writes stay with FlashAttention."""

from functools import cache

import torch
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl

from .. import runtime


@cache
def reader(scale):
    from tileops.attention import GQAPagedFwdOp

    return GQAPagedFwdOp(is_causal=True, sm_scale=scale)


def _direct_kv_layout(cache):
    """Check the interleaved BF16 view before TileOPs could pack the whole pool."""
    # vLLM presents [page, head, token, K|V]. K and V share the same strides.
    pages, heads, tokens, width = cache.shape
    pitch, head, row, channel = cache.stride()
    return (
        pages > 0
        and tokens > 0
        and channel == 1
        and head >= width
        and row >= heads * head
        and pitch >= tokens * row
        and pitch % row == 0
        and head % 8 == row % 8 == 0
        and cache.data_ptr() % 16 == 0
    )


class TileAttentionBackend(FlashAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return TileAttention


class TileAttention(runtime.QwenRoutes, FlashAttentionImpl):
    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        m = attn_metadata
        native = super().forward

        def fallback():
            return native(
                layer, query, key, value, kv_cache, m, output, output_scale, output_block_scale
            )

        if (
            not self._tile_enabled("gqa")
            or m is None
            or m.causal is not True
            or self.attn_type != AttentionType.DECODER
            or self.dcp_world_size != 1
            or self.sliding_window != (-1, -1)
            or self.logits_soft_cap != 0
            or self.alibi_slopes is not None
            or self.sinks is not None
            or output_scale is not None
            or output_block_scale is not None
            or m.mm_prefix_query_range_tensor is not None
            or m.num_actual_tokens <= 0
            or (self.num_heads, self.num_kv_heads, self.head_size) != (24, 4, 256)
            or kv_cache.dtype != torch.bfloat16
            or query.dtype != torch.bfloat16
            or kv_cache.ndim != 4
            or kv_cache.shape[1] != 4
            or kv_cache.shape[-1] != 512
            or torch.is_grad_enabled()
            or not _direct_kv_layout(kv_cache)
        ):
            return fallback()
        n = m.num_actual_tokens
        # Both views keep the original physical page IDs, including gaps between pages.
        k, v = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        if runtime.probing:
            runtime.mark("gqa", n)
            runtime.mark("physical", n)
        y = reader(self.scale)(query[:n], k, v, m.block_table, m.seq_lens, m.query_start_loc)
        if runtime.checking:
            runtime.compare(
                "gqa/decode" if m.max_query_len == 1 else "gqa/prefill", y, lambda: fallback()[:n]
            )
        output[:n].copy_(y)
        return output
