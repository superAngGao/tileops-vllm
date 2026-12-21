"""Qwen image patches and packed, non-causal visual self-attention."""

from functools import cache

import torch
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
from vllm.model_executor.layers.conv import Conv3dLayer
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .. import runtime
from ..compat import supported
from .linear import gemm


@cache
def varlen(scale):
    from tileops.attention import GQAVarlenFwdOp

    return GQAVarlenFwdOp(is_causal=False, sm_scale=scale)


@cache
def rotary():
    from tileops.rope import RoPECosSinFwdOp

    return RoPECosSinFwdOp(interleaved=False, inplace=False)


@ApplyRotaryEmb.register_oot
class TileVisionRotary(runtime.QwenRoutes, ApplyRotaryEmb):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tile_rotary = supported() and self.is_neox_style

    def forward_cuda(self, x, cos, sin):
        native = super().forward_cuda
        if (
            not self._tile_enabled("rotary")
            or not self._tile_rotary
            or torch.is_grad_enabled()
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.ndim != 4
            or x.shape[0] != 2
            or x.shape[2:] != (16, 72)
            or not 0 < x.size(1) <= 1024
            or not x.is_contiguous()
            or any(
                t.shape != (x.size(1), 36)
                or t.device != x.device
                or t.dtype not in (torch.bfloat16, torch.float32)
                for t in (cos, sin)
            )
        ):
            return native(x, cos, sin)
        # vLLM stacks Q/K in the batch dimension and leaves V out of this call.
        qk, c, s, shape, dtype = self._pre_process(x, cos, sin)
        out = self._post_process(rotary()(qk, c, s), shape, dtype)
        if runtime.checking:
            runtime.compare("rotary/y", out, lambda: native(x, cos, sin))
        return out


@Conv3dLayer.register_oot
class TilePatch(runtime.QwenRoutes, Conv3dLayer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tile_patch = supported() and self.enable_linear and self.kernel_size == (2, 16, 16)

    def _forward_mulmat(self, x):
        # vLLM already verified the linear fast path. Require one output per patch.
        if (
            not self._tile_enabled("patch")
            or not self._tile_patch
            or torch.is_grad_enabled()
            or not x.is_cuda
            or x.shape[1:] != (3, 2, 16, 16)
            or not 0 < x.shape[0] <= 1024
            or self.weight.shape != (1152, 3, 2, 16, 16)
            or self.bias is None
            or self.bias.shape != (1152,)
            or any(
                t.device != x.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
                for t in (x, self.weight, self.bias)
            )
        ):
            return super()._forward_mulmat(x)
        y = gemm()(x.flatten(1), self.weight.detach().flatten(1), self.bias.detach())
        y = y.view(x.size(0), 1152, 1, 1, 1)
        if runtime.checking:
            native = super()._forward_mulmat
            runtime.compare("patch/y", y, lambda: native(x))
        return y


@MMEncoderAttention.register_oot
class TileVisionAttention(runtime.QwenRoutes, MMEncoderAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tile_vision = (
            supported()
            and self.attn_backend == AttentionBackendEnum.FLASH_ATTN
            and not self.fp8_enabled
            and (self.num_heads, self.num_kv_heads, self.head_size) == (16, 16, 72)
        )

    def forward_cuda(
        self, query, key, value, cu_seqlens=None, max_seqlen=None, sequence_lengths=None
    ):
        native = super().forward_cuda
        if (
            not self._tile_enabled("vision")
            or not self._tile_vision
            or torch.is_grad_enabled()
            or not query.is_cuda
            or query.ndim != 4
            or query.size(0) != 1
            or query.shape[2:] != (16, 72)
            or not 0 < query.size(1) <= 1024
            or sequence_lengths is not None
            or cu_seqlens is None
            or cu_seqlens.device != query.device
            or cu_seqlens.dtype != torch.int32
            or cu_seqlens.ndim != 1
            or cu_seqlens.numel() not in (2, 3)
            or not cu_seqlens.is_contiguous()
            or any(
                t.device != query.device or t.dtype != torch.bfloat16 or t.shape != query.shape
                for t in (query, key, value)
            )
            or not query.is_contiguous()
            or not key.is_contiguous()
            or value.stride()[1:] not in ((1152, 72, 1), (3456, 72, 1))
            or torch.cuda.is_current_stream_capturing()
        ):
            return native(query, key, value, cu_seqlens, max_seqlen, sequence_lengths)
        # Preserve the per-image boundaries and pass the pitched V view to the op.
        y = varlen(self.scale)(query[0], key[0], value[0], cu_seqlens, cu_seqlens)
        y = y.view_as(query)
        if runtime.checking:
            runtime.compare(
                f"vision/{cu_seqlens.numel() - 1}",
                y,
                lambda: native(query, key, value, cu_seqlens, max_seqlen, sequence_lengths),
            )
        return y
