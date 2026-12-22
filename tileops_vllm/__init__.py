"""vLLM general plugin. No registration on ordinary import."""

from functools import cache
from importlib.metadata import version


@cache
def register():
    if version("vllm").split("+")[0] != "0.35.0":
        return
    from importlib.util import find_spec

    if find_spec("tileops") is None:
        import warnings

        warnings.warn(
            "TileOPs sources are missing. Skipping tileops-vllm registration.", stacklevel=2
        )
        return
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        return
    import multiprocessing as mp

    from vllm import envs

    if not envs.VLLM_ENABLE_V1_MULTIPROCESSING or mp.parent_process() is not None:
        from .adapters import register_oot

        register_oot()

    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    if not AttentionBackendEnum.CUSTOM.is_overridden():
        register_backend(
            AttentionBackendEnum.CUSTOM, "tileops_vllm.adapters.attention.TileAttentionBackend"
        )
