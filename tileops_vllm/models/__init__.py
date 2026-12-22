"""Explicit model choices. Importing these helpers does not import torch or vLLM."""

from importlib.metadata import version


def qwen27_overrides() -> dict[str, str]:
    """Select the dense 27B model implementation in a separate vLLM process."""
    if version("vllm").split("+")[0] != "0.35.0":
        raise RuntimeError("Qwen3.8-27B integration requires vLLM 0.35.0")
    return {
        "Qwen3_5ForConditionalGeneration": (
            "tileops_vllm.models.qwen3_8.model:TileOpsQwen27ForConditionalGeneration"
        )
    }
