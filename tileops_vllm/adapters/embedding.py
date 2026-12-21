"""TP1 embedding lookup with the original weight and int32 token IDs."""

from functools import cache

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)

from .. import runtime
from ..compat import supported


@cache
def embedding():
    from tileops.indexing import EmbeddingFwdOp

    return EmbeddingFwdOp()


@VocabParallelEmbedding.register_oot
class TileVocabEmbedding(runtime.QwenRoutes, VocabParallelEmbedding):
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
            not self._tile_enabled("embedding")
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
