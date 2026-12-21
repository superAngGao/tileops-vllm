"""SwiGLU activation through the vLLM CustomOp interface."""

from functools import cache

import torch
from vllm.model_executor.layers.activation import SiluAndMul

from .. import runtime
from ..compat import supported


@cache
def activation():
    from tileops.elementwise import SiLUAndMulFwdOp

    return SiLUAndMulFwdOp()


def eligible(x):
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and not torch.is_grad_enabled()
        and x.numel() > 0
    )


@SiluAndMul.register_oot
class TileSilu(runtime.QwenRoutes, SiluAndMul):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._candidate = supported()

    def forward_cuda(self, x):
        native = super().forward_cuda
        if not (
            self._candidate
            and self._tile_enabled("silu")
            and eligible(x)
            and x.ndim == 2
            and x.size(-1) == 34816
        ):
            return native(x)
        if runtime.probing:
            runtime.mark("silu", x.size(0))
        y = activation()(x)
        if runtime.checking:
            runtime.compare("silu/y", y, lambda: native(x))
        return y
