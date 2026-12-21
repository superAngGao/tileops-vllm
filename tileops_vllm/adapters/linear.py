"""vLLM 0.35.0 only. Keep weight loading, collectives and bias handling in vLLM."""

from functools import cache

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)

from .. import runtime
from ..compat import supported


MLP = {(34816, 5120), (5120, 17408)}
PROJECTIONS = {(14336, 5120), (5120, 6144), (16384, 5120)}


def _linear_group(layer, shape):
    if shape in MLP:
        return "gemm"
    if shape in PROJECTIONS:
        return "proj"
    if (
        shape == (96, 5120)
        and isinstance(layer, MergedColumnParallelLinear)
        and layer.prefix.rsplit(".", 1)[-1] == "in_proj_ba"
    ):
        return "ba"
    return None


@cache
def gemm():
    from tileops.gemm import GEMMFwdOp

    return GEMMFwdOp(trans_b=True)


class _LinearMixin(runtime.QwenRoutes):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        method = self.quant_method
        if (
            type(method) not in (UnquantizedLinearMethod, UnquantizedEmbeddingMethod)
            or self.tp_size != 1
            or not supported()
        ):
            return
        shape = tuple(self.weight.shape)
        if isinstance(self, ParallelLMHead):
            if (
                type(method) is not UnquantizedEmbeddingMethod
                or shape != (248320, 5120)
                or self.org_vocab_size != self.num_embeddings
                or self.num_embeddings != 248320
                or self.has_bias
            ):
                return
            group = "head"
        elif type(method) is UnquantizedLinearMethod:
            group = _linear_group(self, shape)
        else:
            return
        if group is None:
            return
        if group in ("ba", "head"):
            cfg = get_current_vllm_config_or_none()
            if cfg.lora_config is not None or cfg.speculative_config is not None:
                return
        original = method.apply
        owner_id = id(self)

        def apply(layer, x, bias=None):
            weight = layer.weight
            if (
                id(layer) != owner_id
                or not layer._tile_enabled(group)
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


@ParallelLMHead.register_oot
class TileLMHead(_LinearMixin, ParallelLMHead):
    """Only intercept the unquantized apply path selected by LogitsProcessor."""
