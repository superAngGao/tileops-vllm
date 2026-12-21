"""Scope of the 27B validation build, independent of individual kernel guards."""

import torch
from vllm import envs
from vllm.config import get_current_vllm_config_or_none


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
