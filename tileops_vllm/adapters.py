"""vLLM 0.35.0 only. Keep weight loading, collectives and bias handling in vLLM."""

from functools import cache

import torch
from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qwen
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import ChunkGatedDeltaRule
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)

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
def embedding():
    from tileops.indexing import EmbeddingFwdOp

    return EmbeddingFwdOp()


@VocabParallelEmbedding.register_oot
class TileVocabEmbedding(VocabParallelEmbedding):
    """Read the original table before the TP1 implementation casts IDs to long."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = get_current_vllm_config_or_none()
        self._tile_embedding = (
            self.tp_size == 1
            and self.org_vocab_size == self.num_embeddings == 248320
            and supported()
            and cfg.lora_config is None
            and cfg.speculative_config is None
            and (
                cfg.model_config.multimodal_config is None
                or cfg.model_config.multimodal_config.language_model_only
            )
        )

    def forward(self, input_):
        if (
            "embedding" not in runtime.active
            or not self._tile_embedding
            or type(self.quant_method) is not UnquantizedEmbeddingMethod
            or torch.is_grad_enabled()
            or input_.dtype != torch.int32
            or not input_.is_cuda
            or input_.ndim != 1
            or not input_.numel()
            or not input_.is_contiguous()
        ):
            return super().forward(input_)
        weight = self.weight
        if (
            weight.shape != (248320, 5120)
            or weight.dtype != torch.bfloat16
            or weight.device != input_.device
            or not weight.is_contiguous()
        ):
            return super().forward(input_)
        # The text runner supplies validated vocabulary IDs. Never cache the
        # parameter or synchronize on ID values during CUDA graph capture.
        y = embedding()(input_, weight.detach())
        if runtime.probing:
            runtime.mark("embedding", input_.numel())
        if runtime.checking:
            native = super().forward
            key = "embedding/single" if input_.numel() == 1 else "embedding/multi"
            runtime.compare(key, y, lambda: native(input_))
        return y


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
def gdn(offsets_dtype):
    from tileops.linear_attention import GDNFwdOp

    # Earlier packed kernels accepted FP32 gates but rounded the inverse too early.
    # Require the revision that also takes native device offsets.
    if not hasattr(GDNFwdOp(), "offsets_dtype"):
        return None
    return GDNFwdOp(state_v_first=True, gate_dtype=torch.float32, offsets_dtype=offsets_dtype)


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
            or kw.get("aiter_prefill_metadata") is not None
            or any(
                kw.get(name) is None
                for name in ("q", "k", "v", "g", "beta", "initial_state", "cu_seqlens")
            )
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
            or q.ndim != 4
            or q.shape[0] != 1
            or not 2 <= q.shape[1] <= 1024
            or q.shape[2:] != (16, 128)
            or k.shape != q.shape
            or v.shape != (1, q.shape[1], 48, 128)
            or k.dtype != q.dtype
            or v.dtype != q.dtype
            or g.shape != v.shape[:-1]
            or beta.shape != g.shape
            or cu.ndim != 1
            or not 2 <= cu.numel() <= 5
            or not cu.is_contiguous()
            or not state.is_contiguous()
            or cu.dtype not in (torch.int32, torch.int64)
            or state.shape != (cu.numel() - 1, 48, 128, 128)
            or any(t.device != q.device for t in (k, v, g, beta, cu, state))
            or state.dtype != torch.float32
        ):
            return native(*args, **kw)
        if g.dtype != torch.float32 or beta.dtype != torch.float32:
            return native(*args, **kw)
        op = gdn(cu.dtype)
        if op is None:
            return native(*args, **kw)
        y, last = op(q, k, v, g, beta, state, cu_seqlens=cu)
        if runtime.checking:
            ref = native(*args, **kw)
            runtime.calls[f"gdn/gates/{g.dtype}"] += 1
            runtime.calls[f"gdn/offsets/{cu.dtype}"] += 1
            runtime.compare("gdn/y", y, lambda: ref[0])
            runtime.compare("gdn/state", last, lambda: ref[1])
        return y, last


@cache
def recurrent(low_precision_bias=False):
    from tileops.linear_attention import GDNFwdOp

    if low_precision_bias and not hasattr(recurrent(), "dt_bias_dtype"):
        return recurrent()
    return GDNFwdOp(
        **({"dt_bias_dtype": torch.bfloat16} if low_precision_bias else {}),
        state_v_first=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )


@cache
def _conv_update():
    from tileops.mamba import CausalConv1dUpdateFwdOp

    if not hasattr(CausalConv1dUpdateFwdOp(), "round_products"):
        return None
    return CausalConv1dUpdateFwdOp(round_products=True)


def _decode_slots(indices, n):
    """Share conversion only while this forward's block table is immutable.

    The cache belongs to one ForwardContext. CUDA graph replays run the two
    captured operations on the updated input table. A new eager step always
    gets fresh values even when the scheduler reuses the same tensor.
    """
    context = get_forward_context() if is_forward_context_available() else None
    if context is not None:
        key = (
            indices,
            n,
            torch.cuda.current_stream(indices.device).cuda_stream if indices.is_cuda else 0,
        )
        cache = context.additional_kwargs.setdefault("tileops_vllm_decode_slots", {})
        if key in cache:
            return cache[key]
    safe = indices[:n].clamp_min(0)
    result = safe, safe - 1
    if context is not None:
        cache[key] = result
    return result


@qwen.QwenGatedDeltaNetAttention.register_oot
class TileRecurrent(qwen.QwenGatedDeltaNetAttention):
    """Replace non-speculative recurrence and optionally the preceding decode convolution."""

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
            or indices.ndim != 1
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
        op = recurrent(self.dt_bias.dtype == torch.bfloat16)
        direct = (
            getattr(op, "supports_padded_decode_pool", False)
            and self.dt_bias.dtype in (torch.bfloat16, torch.float32)
            and self.A_log.dtype == torch.float32
            and self.dt_bias.shape == self.A_log.shape == (48,)
            and self.dt_bias.device == self.A_log.device == mixed_qkv.device
            and slots.dtype == torch.int32
            and pool.shape[1:] == (48, 128, 128)
            and pool.stride()[1:] == (16384, 128, 1)
            and pool.stride(0) >= 48 * 16384
            and pool.stride(0) % 4 == 0
            and pool.shape[0] > 1
            and pool.data_ptr() % 16 == 0
            and core_attn_out.dtype == mixed_qkv.dtype
            and core_attn_out.is_contiguous()
            and core_attn_out.data_ptr() % 16 == 0
            and all(
                core_attn_out.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()
                for t in (pool, conv, mixed_qkv, a, b, slots, self.dt_bias, self.A_log)
            )
            and all(t.device == mixed_qkv.device for t in (pool, conv, a, b, slots, core_attn_out))
            and slots.numel() == n
            and mixed_qkv.shape[0] >= n
            and a[:n].shape == b[:n].shape == (n, 48)
            and core_attn_out[:n].shape == (n, 48, 128)
        )
        if not direct:
            return super()._forward_core_decode_non_spec(
                mixed_qkv, b, a, core_attn_out, attn_metadata
            )
        # vLLM skips block zero, TileOPs skips -1. Rebase a view instead of
        # gathering the states or overwriting the scheduler's indices.
        safe_slots, shifted_slots = _decode_slots(indices, n)
        output = core_attn_out[:n].unsqueeze(1)
        direct_out = getattr(op, "supports_pooled_decode_out", False)
        w = self.conv1d.weight
        history = conv if qwen.is_conv_state_dim_first() else conv.transpose(-1, -2)
        weight = w.view(w.shape[0], w.shape[2])
        update = None
        if (
            "conv" in runtime.active
            and history.shape == (pool.shape[0], 10240, 3)
            and history.stride()[1:] == (1, 10240)
            and history.stride(0) >= 30720
            and history.stride(0) % 8 == 0
            and history.data_ptr() % 16 == 0
            and history.dtype == weight.dtype == mixed_qkv.dtype
            and weight.shape == (10240, 4)
            and weight.is_contiguous()
            and weight.device == mixed_qkv.device
            and self.conv1d.bias is None
            and self.activation == "silu"
        ):
            update = _conv_update()
        if update is None:
            packed = qwen.causal_conv1d_update(
                mixed_qkv[:n],
                history,
                weight,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=safe_slots,
                validate_data=False,
            )
        else:
            # Only this activation feeds the recurrence. Keep the projection intact.
            compare_conv = runtime.checking and "conv/y" not in runtime.samples
            if compare_conv:
                before = history.index_select(0, safe_slots)
            packed = update(mixed_qkv[:n], weight, history[1:], conv_state_indices=shifted_slots)
            if runtime.probing:
                runtime.mark("conv", n)
            if compare_conv:
                # The independent native check writes a small scratch copy once.
                scratch = (
                    torch.cat((before[:1], before)).transpose(1, 2).contiguous().transpose(1, 2)
                )
                live = slots > 0
                ref = qwen.causal_conv1d_update(
                    mixed_qkv[:n].clone(),
                    scratch,
                    weight,
                    None,
                    "silu",
                    conv_state_indices=torch.arange(
                        1, n + 1, device=slots.device, dtype=torch.int32
                    ),
                    validate_data=False,
                )
                runtime.compare("conv/y", packed[live], lambda: ref[live])
                runtime.compare(
                    "conv/state",
                    history.index_select(0, safe_slots)[live],
                    lambda: scratch[1:][live],
                )
            elif runtime.checking:
                runtime.calls["conv/y"] += 1
                runtime.calls["conv/state"] += 1
        query, key, value = packed.split([2048, 2048, 6144], dim=-1)
        check = runtime.checking and "decode/y" not in runtime.samples
        if check:
            # Never gather a negative graph-padding slot, even during comparison.
            initial = pool.index_select(0, safe_slots)
        if runtime.probing:
            runtime.mark("decode", n)
            runtime.mark("pooled", n)
            if direct_out:
                runtime.mark("direct_out", n)
        y, _ = op(
            query.view(n, 1, 16, 128),
            key.view(n, 1, 16, 128),
            value.view(n, 1, 48, 128),
            a[:n].view(n, 1, 48),
            b[:n].view(n, 1, 48),
            pool[1:],
            state_indices=shifted_slots,
            **({"out": output} if direct_out else {}),
            A_log=self.A_log.detach(),
            dt_bias=self.dt_bias.detach().to(getattr(op, "dt_bias_dtype", torch.float32)),
        )
        if not direct_out:
            y.masked_fill_((slots <= 0).view(n, 1, 1, 1), 0)
            output.copy_(y)
        if runtime.checking:
            if check:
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
                mask = (slots > 0).view(n, 1, 1, 1)
                runtime.compare("decode/y", y, lambda: torch.where(mask, out, 0.0))
                runtime.compare(
                    "decode/state",
                    pool.index_select(0, safe_slots),
                    lambda: torch.where(mask, ref[1:], initial),
                )
            else:
                runtime.calls["decode/y"] += 1
                runtime.calls["decode/state"] += 1
