"""Fuse the dense MLP's gate/up projection and SwiGLU during long prefill."""

from functools import cache

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP


# Threshold for this NVIDIA path, measured in rows scheduled into one MLP call.
MIN_FUSED_ROWS = 2048


@cache
def gate_up():
    from tileops.gemm import GEMMFwdOp

    return GEMMFwdOp(trans_b=True, activation="silu_and_mul")


class TileQwen27MLP(Qwen3MoeMLP):
    """Retain the exact native submodules, parameter names and shard loaders."""

    def __init__(self, original):
        # The native decoder tests isinstance(mlp, Qwen3MoeMLP) before calling
        # forward_fused. Do not wrap the MLP under a new checkpoint prefix.
        torch.nn.Module.__init__(self)
        self.gate_up_proj = original.gate_up_proj
        self.act_fn = original.act_fn
        self.down_proj = original.down_proj
        self.expert_gate = original.expert_gate
        self.training = original.training
        self.tile_calls = 0

    def forward(self, x):
        proj = self.gate_up_proj
        if (
            not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or x.shape[0] < MIN_FUSED_ROWS
            or x.shape[1] != 5120
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or torch.is_grad_enabled()
            or not x.is_contiguous()
            or self.expert_gate is not None
            or proj.tp_size != 1
            or proj.bias is not None
            or type(proj.quant_method) is not UnquantizedLinearMethod
            or type(self.down_proj.quant_method) is not UnquantizedLinearMethod
        ):
            return super().forward(x)
        weight = proj.weight
        if (
            weight.shape != (34816, 5120)
            or weight.dtype != x.dtype
            or weight.device != x.device
            or not weight.is_contiguous()
        ):
            return super().forward(x)
        # vLLM stores [gate; up] in the same order as TileOPs. Do not repack.
        intermediate = gate_up()(x, weight.detach())
        self.tile_calls += 1
        output, _ = self.down_proj(intermediate)
        return output
