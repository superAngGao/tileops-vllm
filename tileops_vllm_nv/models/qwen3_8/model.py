"""Use the native Qwen3.5 architecture key used by the Qwen3.8-27B checkpoint."""

from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
from vllm.models.qwen3_5.nvidia.model import Qwen3_5ForConditionalGeneration

from tileops_vllm.compat import supported
from .layers import TileQwen27MLP


def matches_27b(cfg):
    mc = cfg.model_config
    text = mc.hf_text_config
    return (
        supported()
        and mc.multimodal_config is not None
        and mc.multimodal_config.language_model_only
        and text.num_hidden_layers == 64
        and text.intermediate_size == 17408
        and text.hidden_act == "silu"
        and cfg.lora_config is None
        and cfg.speculative_config is None
    )


class TileOpsQwen27ForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Retain all attention, recurrent state, embedding and loading paths."""

    def __init__(self, *, vllm_config, prefix="model"):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if not matches_27b(vllm_config):
            return
        for layer in self.language_model.model.layers:
            mlp = layer.mlp
            if type(mlp) is Qwen3MoeMLP and mlp.expert_gate is None:
                layer.mlp = TileQwen27MLP(mlp)

    def extra_repr(self):
        mlps = [
            layer.mlp
            for layer in self.language_model.model.layers
            if isinstance(getattr(layer, "mlp", None), TileQwen27MLP)
        ]
        return f"tile27_layers={len(mlps)},tile27_calls={sum(m.tile_calls for m in mlps)}"
