"""Explicit model choices. Importing these helpers does not import torch or vLLM."""

from importlib.metadata import version


def flash_next_overrides() -> dict[str, str]:
    """Pass to LLM(model_class_overrides=...) in a dedicated process.

    vLLM invokes ModelRegistry.register_model on the engine and worker sides.
    Keep the checkpoint architecture key for hybrid-cache and PLE configuration.
    """
    if version("vllm").split("+")[0] != "0.35.0":
        raise RuntimeError("Flash-Next integration requires vLLM 0.35.0")
    return {
        "Qwen4ExpForConditionalGeneration": (
            "tileops_vllm_nv.models.qwen3_8_flash_next.model:TileOpsFlashNextForConditionalGeneration"
        )
    }


def qwen27_overrides() -> dict[str, str]:
    """Select the dense 27B model implementation in a separate vLLM process."""
    if version("vllm").split("+")[0] != "0.35.0":
        raise RuntimeError("Qwen3.8-27B integration requires vLLM 0.35.0")
    return {
        "Qwen3_5ForConditionalGeneration": (
            "tileops_vllm_nv.models.qwen3_8.model:TileOpsQwen27ForConditionalGeneration"
        )
    }
