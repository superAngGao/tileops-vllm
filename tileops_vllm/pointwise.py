"""Opt-in probes for C02 and C11. Load only through select before constructing models."""

from functools import cache

import torch
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import GemmaRMSNorm

from . import runtime
from .adapters import supported


@cache
def activation():
    from tileops.elementwise import SiLUAndMulFwdOp

    return SiLUAndMulFwdOp()


@cache
def norm(width, eps, add):
    from tileops.norm import FusedAddRMSNormFwdOp, RMSNormFwdOp

    if add:
        return FusedAddRMSNormFwdOp(eps=eps, zero_centered=True)
    return RMSNormFwdOp((width,), eps=eps, zero_centered=True)


def eligible(x):
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and not torch.is_grad_enabled()
        and x.numel() > 0
    )


@SiluAndMul.register_oot
class TileSilu(SiluAndMul):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._candidate = supported()

    def forward_cuda(self, x):
        native = super().forward_cuda
        if not (
            self._candidate
            and "silu" in runtime.active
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


@GemmaRMSNorm.register_oot
class TileGemma(GemmaRMSNorm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._candidate = supported()

    def forward_cuda(self, x, residual=None):
        native = super().forward_cuda
        width = x.size(-1)
        add = residual is not None
        if not (
            self._candidate
            and "norm" in runtime.active
            and eligible(x)
            and width in (256, 5120)
            and x.ndim in (2, 3)
            and self.weight.shape == (width,)
            and self.weight.dtype == x.dtype
            and (
                not add
                or (
                    eligible(residual)
                    and x.shape == residual.shape
                    and width == 5120
                    and x.ndim == 2
                )
            )
        ):
            return native(x, residual)
        if runtime.probing:
            runtime.mark("norm", x.size(0))
        op = norm(width, self.variance_epsilon, add)
        weight = self.weight.detach()
        y = op(x, residual, weight) if add else op(x, weight)
        if runtime.checking:
            if add:
                # Preserve the caller's tensors even when a reference implementation writes back.
                if "norm/add" not in runtime.samples:
                    ref = native(x.clone(), residual.clone())
                    runtime.compare("norm/add", y[0], lambda: ref[0])
                    runtime.compare("norm/residual", y[1], lambda: ref[1])
                else:
                    runtime.calls["norm/add"] += 1
                    runtime.calls["norm/residual"] += 1
            else:
                runtime.compare(f"norm/{width}", y, lambda: native(x))
        return y
