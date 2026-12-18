"""Experimental BF16 paged attention read. Cache writes stay with FlashAttention."""

from functools import cache

import torch
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl

from . import runtime


@cache
def reader(scale):
    from tileops.attention import GQAPagedFwdOp

    return GQAPagedFwdOp(is_causal=True, sm_scale=scale)


class TileAttentionBackend(FlashAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return TileAttention


class TileAttention(FlashAttentionImpl):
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
            "gqa" not in runtime.active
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
        ):
            return fallback()
        n = m.num_actual_tokens
        # Only gather the pages addressable in this batch, never the full KV pool.
        table = m.block_table
        if getattr(reader(self.scale), "supports_interleaved_kv", False) and kv_cache.stride() == (
            kv_cache.size(2) * 2048,
            512,
            2048,
            1,
        ):
            # Preserve physical page IDs. The table may contain stale IDs after seq_lens.
            pages, local = kv_cache.transpose(1, 2), table
        else:
            width = table.shape[1]
            ids = table.flatten().clamp(0, kv_cache.shape[0] - 1)
            pages = kv_cache.index_select(0, ids).transpose(1, 2)
            local = torch.arange(ids.numel(), device=query.device, dtype=torch.int32).view(
                -1, width
            )
        k, v = pages.chunk(2, dim=-1)
        if runtime.probing:
            runtime.mark("gqa", n)
            runtime.mark("physical" if local is table else "gathered", n)
        y = reader(self.scale)(query[:n].contiguous(), k, v, local, m.seq_lens, m.query_start_loc)
        if runtime.checking:
            runtime.compare(
                "gqa/decode" if m.max_query_len == 1 else "gqa/prefill", y, lambda: fallback()[:n]
            )
        output[:n].copy_(y)
        return output
