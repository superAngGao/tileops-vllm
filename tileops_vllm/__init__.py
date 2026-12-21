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
        from . import adapters  # noqa: F401
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    if not AttentionBackendEnum.CUSTOM.is_overridden():
        register_backend(AttentionBackendEnum.CUSTOM, "tileops_vllm.attention.TileAttentionBackend")


def select(*groups):
    """Choose kernels before creating a single-process LLM. This cannot change a replayed graph."""
    from . import runtime

    unknown = set(groups) - {
        "gemm",
        "proj",
        "gqa",
        "gdn",
        "decode",
        "conv",
        "silu",
        "norm",
        "embedding",
    }
    if "conv" in groups and "decode" not in groups:
        raise ValueError("conv requires the packed decode adapter")
    if unknown:
        raise ValueError(f"Unknown kernel groups: {sorted(unknown)}")
    from vllm import envs

    if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
        raise RuntimeError("select requires VLLM_ENABLE_V1_MULTIPROCESSING=0")
    if not groups:
        raise ValueError("Specify at least one kernel group")
    if {"silu", "norm"}.intersection(groups):
        from . import pointwise  # noqa: F401
    runtime.configure("+".join(groups), False)
