"""Limit the adapters to the validated text profile of each model instance."""

TEXT_GROUPS = frozenset("gemm proj head embedding gdn decode conv gqa".split())


class QwenRoutes:
    """Resolve the single text profile once, including in spawned vLLM workers."""

    _tile_profile = frozenset()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from vllm.config import get_current_vllm_config_or_none

        from .compat import supported

        cfg = get_current_vllm_config_or_none()
        options = getattr(cfg, "additional_config", None)
        if (
            isinstance(options, dict)
            and options.get("tileops_profile") == "qwen27-text"
            and supported()
            and cfg.model_config.hf_text_config.num_hidden_layers == 64
            and cfg.lora_config is None
            and cfg.speculative_config is None
        ):
            self._tile_profile = TEXT_GROUPS

    def _tile_enabled(self, group):
        return group in self._tile_profile
