"""Standalone gated and zero-centered RMSNorm adapters."""

from functools import cache

from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNormGated

from .. import runtime
from ..compat import supported
from .activation import eligible


@cache
def norm(width, eps, add):
    from tileops.norm import FusedAddRMSNormFwdOp, RMSNormFwdOp

    if add:
        return FusedAddRMSNormFwdOp(eps=eps, zero_centered=True)
    return RMSNormFwdOp((width,), eps=eps, zero_centered=True)


@cache
def gated_norm(eps):
    from tileops.norm import RMSNormGatedFwdOp

    return RMSNormGatedFwdOp(eps=eps, norm_before_gate=True, activation="silu")


@RMSNormGated.register_oot
class TileGatedNorm(runtime.QwenRoutes, RMSNormGated):
    """Only the standalone call. Do not split vLLM's fused GDN forward."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._candidate = (
            supported()
            and self.group_size is None
            and self.norm_before_gate
            and self.activation == "silu"
        )

    def forward_cuda(self, x, z=None):
        native = super().forward_cuda
        if (
            not self._candidate
            or not self._tile_enabled("gated")
            or not eligible(x)
            or x.shape[1:] != (48, 128)
            or z is None
            or z.shape != x.shape
            or z.dtype != x.dtype
            or z.device != x.device
            or z.stride(-1) != 1
            or self.weight.shape != (128,)
            or self.weight.dtype != x.dtype
            or self.weight.device != x.device
            or not self.weight.is_contiguous()
        ):
            return native(x, z)
        y = gated_norm(self.eps)(x, self.weight.detach(), None, z)
        if runtime.probing:
            runtime.mark("gated", x.shape[0])
        if runtime.checking:
            runtime.compare("gated/y", y, lambda: native(x, z))
        return y


@GemmaRMSNorm.register_oot
class TileGemma(runtime.QwenRoutes, GemmaRMSNorm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._candidate = supported()

    def forward_cuda(self, x, residual=None):
        native = super().forward_cuda
        width = x.size(-1)
        add = residual is not None
        if not (
            self._candidate
            and self._tile_enabled("norm")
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
