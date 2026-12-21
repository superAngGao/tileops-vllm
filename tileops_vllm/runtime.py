"""Per-model settings plus worker-local controls for offline comparisons."""

from collections import Counter

active = {"gemm"}
checking = False
calls = Counter()
samples = {}

TEXT_GROUPS = frozenset("gemm proj head embedding gdn decode conv gqa".split())
ALL_GROUPS = TEXT_GROUPS | {"ba", "gated", "norm", "silu", "patch", "rotary", "vision"}
PROFILES = {"qwen27-text": TEXT_GROUPS, "qwen27": ALL_GROUPS}


class QwenRoutes:
    """Read a model's profile once, including inside a spawned vLLM worker."""

    _tile_profile = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        options = getattr(cfg, "additional_config", None)
        name = options.get("tileops_profile") if isinstance(options, dict) else None
        if isinstance(name, str) and name in PROFILES:
            from .compat import supported

            eligible = (
                supported()
                and getattr(cfg.model_config.hf_text_config, "num_hidden_layers", None) == 64
                and cfg.lora_config is None
                and cfg.speculative_config is None
            )
            self._tile_profile = PROFILES[name] if eligible else frozenset()

    def _tile_enabled(self, group):
        return group in (active if self._tile_profile is None else self._tile_profile)


def configure(mode, check):
    global active, checking
    previous = {"calls": dict(calls), "samples": dict(samples)}
    active = set(mode.split("+"))
    checking = check
    calls.clear()
    samples.clear()
    return previous


def compare(key, actual, reference):
    if not checking:
        return
    calls[key] += 1
    if key not in samples:
        import torch

        ref = reference()
        assert actual.shape == ref.shape and actual.dtype == ref.dtype
        a, b = actual.float(), ref.float()
        error = (a - b).abs()
        if not torch.isfinite(error).all().item():
            raise ValueError(f"{key} nonfinite output")
        samples[key] = {
            "shape": list(a.shape),
            "max_abs": error.max().item(),
            "relative_l2": (
                torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-8)
            ).item(),
        }


probing = False
captured = Counter()


def mark(group, n):
    import torch

    if torch.cuda.is_current_stream_capturing():
        captured[f"{group}/{n}"] += 1
