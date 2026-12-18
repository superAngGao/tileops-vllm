"""vLLM 0.35.0 only. Keep weight loading, collectives and bias handling in vLLM."""

from functools import cache

import torch
from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qwen
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import ChunkGatedDeltaRule

from . import runtime

MLP = {(34816, 5120), (5120, 17408)}
PROJECTIONS = {(14336, 5120), (5120, 6144), (16384, 5120)}


def supported():
    cfg = get_current_vllm_config_or_none()
    if cfg is None:
        return False
    mc = cfg.model_config
    return (
        not envs.VLLM_BATCH_INVARIANT
        and (
            mc.enforce_eager
            or (
                cfg.compilation_config.mode == 0
                and cfg.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY"
            )
        )
        and mc.dtype == torch.bfloat16
        and mc.quantization is None
        and mc.hf_text_config.model_type == "qwen3_5_text"
        and mc.hf_text_config.hidden_size == 5120
        and cfg.parallel_config.tensor_parallel_size == 1
        and cfg.parallel_config.pipeline_parallel_size == 1
        and torch.cuda.get_device_capability() == (9, 0)
    )


@cache
def gemm():
    from tileops.gemm import GEMMFwdOp

    return GEMMFwdOp(trans_b=True)


class _LinearMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        method = self.quant_method
        if type(method) is not UnquantizedLinearMethod or self.tp_size != 1 or not supported():
            return
        shape = tuple(self.weight.shape)
        if shape not in MLP | PROJECTIONS:
            return
        group = "gemm" if shape in MLP else "proj"
        original = method.apply

        def apply(layer, x, bias=None):
            weight = layer.weight
            if (
                group not in runtime.active
                or bias is not None
                or x.ndim != 2
                or x.shape[0] == 0
                or tuple(weight.shape) != shape
                or x.shape[1] != shape[1]
                or x.dtype != torch.bfloat16
                or weight.dtype != x.dtype
                or not x.is_cuda
                or x.device != weight.device
                or not x.is_contiguous()
                or not weight.is_contiguous()
                or torch.is_grad_enabled()
            ):
                return original(layer, x, bias)
            if runtime.probing:
                runtime.mark(group, x.shape[0])
            y = gemm()(x, weight.detach())
            if runtime.checking:
                runtime.compare(
                    f"{group}/{shape}/{'single' if x.size(0) == 1 else 'multi'}",
                    y,
                    lambda: original(layer, x, bias),
                )
            return y

        method.apply = apply


@MergedColumnParallelLinear.register_oot
class TileMerged(_LinearMixin, MergedColumnParallelLinear):
    pass


@RowParallelLinear.register_oot
class TileRow(_LinearMixin, RowParallelLinear):
    pass


@QKVParallelLinear.register_oot
class TileQKV(_LinearMixin, QKVParallelLinear):
    pass


@cache
def gdn():
    from tileops.linear_attention import GDNFwdOp

    return GDNFwdOp(state_v_first=True)


@ChunkGatedDeltaRule.register_oot
class TileChunk(ChunkGatedDeltaRule):
    def __init__(self):
        super().__init__()
        self._supported = supported()

    def forward_native(self, *args, **kw):
        native = super().forward_native
        if (
            not self._supported
            or "gdn" not in runtime.active
            or args
            or not kw.get("output_final_state")
            or kw.get("core_attn_out") is not None
            or kw.get("use_qk_l2norm_in_kernel", True)
            or torch.is_grad_enabled()
        ):
            return native(*args, **kw)
        q, k, v, g, beta, state, cu = (
            kw[x] for x in ("q", "k", "v", "g", "beta", "initial_state", "cu_seqlens")
        )
        if (
            q.dtype != torch.bfloat16
            or q.shape[0] != 1
            or q.shape[1] < 2
            or q.shape[2:] != (16, 128)
            or v.shape[2:] != (48, 128)
            or state is None
            or state.dtype != torch.float32
            or cu is None
        ):
            return native(*args, **kw)
        if not getattr(gdn(), "supports_fp32_prefill_gates", False):
            g, beta = g.to(q.dtype), beta.to(q.dtype)
        elif g.dtype != beta.dtype or g.dtype not in (q.dtype, torch.float32):
            return native(*args, **kw)
        y, last = gdn()(q, k, v, g, beta, state, cu_seqlens=cu.long())
        if runtime.checking:
            ref = native(*args, **kw)
            runtime.calls[f"gdn/gates/{g.dtype}"] += 1
            runtime.compare("gdn/y", y, lambda: ref[0])
            runtime.compare("gdn/state", last, lambda: ref[1])
        return y, last


@cache
def recurrent():
    from tileops.linear_attention import GDNFwdOp

    return GDNFwdOp(
        state_v_first=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )


@qwen.QwenGatedDeltaNetAttention.register_oot
class TileRecurrent(qwen.QwenGatedDeltaNetAttention):
    """Replace only the packed non-speculative recurrence. Keep vLLM convolution and norm."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tile_decode = (
            supported()
            and not self.use_replayssm
            and self.enable_packed_recurrent_decode
            and not self.gqa_interleaved_layout
            and (self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim)
            == (16, 48, 128, 128)
        )

    def _forward_core_decode_non_spec(self, mixed_qkv, b, a, core_attn_out, attn_metadata):
        n = attn_metadata.num_actual_tokens
        indices = attn_metadata.non_spec_state_indices_tensor
        if (
            "decode" not in runtime.active
            or not self._tile_decode
            or n <= 0
            or attn_metadata.spec_sequence_masks is not None
            or indices is None
            or attn_metadata.num_prefills
            or torch.is_grad_enabled()
            or self.kv_cache[1].dtype != torch.float32
            or mixed_qkv.dtype != torch.bfloat16
            or mixed_qkv.shape[1:] != (10240,)
            or a.dtype != mixed_qkv.dtype
            or b.dtype != a.dtype
        ):
            return super()._forward_core_decode_non_spec(
                mixed_qkv, b, a, core_attn_out, attn_metadata
            )

        # A stock TileOPs pooled call would materialize the entire padded pool.
        # Decide fallback before convolution, which mutates its own cache.
        conv, pool = self.kv_cache[:2]
        slots = indices[:n]
        direct = (
            getattr(recurrent(), "supports_padded_decode_pool", False)
            and slots.ndim == 1
            and slots.dtype == torch.int32
            and pool.shape[1:] == (48, 128, 128)
            and pool.stride()[1:] == (16384, 128, 1)
            and pool.stride(0) >= 48 * 16384
        )
        w = self.conv1d.weight
        packed = qwen.causal_conv1d_update(
            mixed_qkv[:n],
            conv if qwen.is_conv_state_dim_first() else conv.transpose(-1, -2),
            w.view(w.shape[0], w.shape[2]),
            self.conv1d.bias,
            self.activation,
            conv_state_indices=slots,
            validate_data=False,
        )
        query, key, value = packed.split([2048, 2048, 6144], dim=-1)
        check = runtime.checking and "decode/y" not in runtime.samples
        if check or not direct:
            initial = pool.index_select(0, slots)
        # vLLM reserves zero. TileOPs ignores negative slots.
        kwargs = {"state_indices": slots.masked_fill(slots <= 0, -1)} if direct else {}
        if runtime.probing:
            runtime.mark("decode", n)
            runtime.mark("pooled" if direct else "staged", n)
        y, last = recurrent()(
            query.view(n, 1, 16, 128),
            key.view(n, 1, 16, 128),
            value.view(n, 1, 48, 128),
            a[:n].view(n, 1, 48),
            b[:n].view(n, 1, 48),
            pool if direct else initial,
            **kwargs,
            A_log=self.A_log.detach().float(),
            dt_bias=self.dt_bias.detach().float(),
        )
        if runtime.checking:
            if "decode/y" not in runtime.samples:
                # Slot zero is reserved for padding in vLLM's packed kernel.
                ref = torch.cat((initial.new_zeros((1, *initial.shape[1:])), initial), dim=0)
                out = torch.empty_like(y)
                qwen.fused_recurrent_gated_delta_rule_packed_decode(
                    mixed_qkv=packed,
                    a=a[:n],
                    b=b[:n],
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    scale=self.head_k_dim**-0.5,
                    initial_state=ref,
                    out=out,
                    ssm_state_indices=torch.arange(1, n + 1, dtype=torch.int32, device=y.device),
                    use_qk_l2norm_in_kernel=True,
                )
                runtime.compare("decode/y", y, lambda: out)
                runtime.compare(
                    "decode/state", pool.index_select(0, slots) if direct else last, lambda: ref[1:]
                )
            else:
                runtime.calls["decode/y"] += 1
                runtime.calls["decode/state"] += 1
        # Padding may enter a captured graph. Preserve the reserved row.
        valid = (slots > 0).view(n, 1, 1, 1)
        if not direct:
            last = torch.where(valid, last, initial)
            qwen.scatter_states(pool, last, slots)
        y = torch.where(valid, y, 0.0)
        core_attn_out[:n].copy_(y[:, 0])
