"""Opt-in Flash-Next model. Cache handling and the decoder loop belong to vLLM."""

import torch
from vllm import envs
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration

from .layers import TileGatedResidual


def supported(config):
    mc = config.model_config
    text = mc.hf_text_config
    pc = config.parallel_config
    return (
        text.model_type == "qwen4_exp_text"
        and (text.hidden_size, text.hc_count, text.hc_lowrank) == (2560, 4, 320)
        and mc.dtype == torch.bfloat16
        and mc.enforce_eager
        and mc.quantization is None
        and mc.multimodal_config.language_model_only
        and config.lora_config is None
        and config.speculative_config is None
        and pc.tensor_parallel_size in (1, 2)
        and pc.pipeline_parallel_size == 1
        and not pc.enable_hc_sp
        and not pc.use_sequence_parallel_moe
        and not envs.VLLM_BATCH_INVARIANT
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        >= 132
    )


class TileOpsFlashNextForConditionalGeneration(Qwen4ExpForConditionalGeneration):
    """Use TileOPs at standalone mix boundaries, before GDN or QSA."""

    def __init__(self, *, vllm_config, prefix: str = "model"):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.tile_mix_indices = []
        if not supported(vllm_config):
            return
        backbone = self.language_model.model
        for i, layer in enumerate(backbone.layers):
            # Other layers consume a pending output via combine_and_mix.
            if i != backbone.start_layer and layer.ple is None:
                continue
            old = layer.attn_hyper_connection
            if not old.use_combine or not old.config.hc_per_branch_norm:
                continue
            # Construct before loading. Preserve parameter names, shard loaders
            # and padding. Never mutate the global decoder or native HC class.
            layer.attn_hyper_connection = TileGatedResidual(
                old.config, prefix=old.input_mix_weight_up.prefix.rsplit(".", 1)[0]
            )
            self.tile_mix_indices.append(i)

    def extra_repr(self):
        # vLLM's built-in get_model_inspection RPC works without pickling a callable.
        layers = self.language_model.model.layers
        counts = ",".join(
            f"{i}:{layers[i].attn_hyper_connection.tile_calls}" for i in self.tile_mix_indices
        )
        return f"tile_mix_calls=[{counts}]"

    def load_weights(self, weights):
        layers = self.language_model.model.layers
        for i in self.tile_mix_indices:
            layers[i].attn_hyper_connection._tile_joint = None
        loaded = super().load_weights(weights)
        for i in self.tile_mix_indices:
            layers[i].attn_hyper_connection.prepare()
        return loaded
