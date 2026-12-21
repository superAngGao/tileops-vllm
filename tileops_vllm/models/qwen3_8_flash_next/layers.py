"""Single-token residual mixing with vLLM's delayed injection convention."""

import torch
from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual


def pack_joint(weight: torch.Tensor, rank: int, streams: int) -> torch.Tensor:
    """Drop vLLM's trailing padding and pre-scale only the low-rank projection."""
    joint = weight[: rank + streams].clone()
    # hc_combine and hc_combine_norm divide injection logits by streams later.
    joint[:rank].div_(streams)
    return joint


class TileGatedResidual(GatedResidual):
    """Keep the original module tree and native combine/combined-mix implementations."""

    def __init__(self, config, *, prefix: str):
        super().__init__(config, prefix=prefix)
        self.register_buffer("_tile_joint", None, persistent=False)
        self._tile_mix = None
        self.tile_calls = 0

    @torch.no_grad()
    def prepare(self):
        """Build a private derived buffer on each successful checkpoint load."""
        self._tile_joint = None
        self._tile_mix = None
        joint = self.input_mix_weight_down_block_inject.weight
        norm = self.hc_norm.weight
        up = self.input_mix_weight_up.weight
        width = self.hc_count * self.hidden_size
        if (
            not joint.is_cuda
            or joint.shape != (self.hc_lowrank + self.hc_count + self.pad_size, width)
            or up.shape != (width, self.hc_lowrank)
            or norm.numel() != width
            or any(
                t.device != joint.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
                for t in (joint, up, norm)
            )
        ):
            return
        from tileops.sequence_modeling import GatedResidualMixFwdOp

        self._tile_joint = pack_joint(joint, self.hc_lowrank, self.hc_count)
        self._tile_mix = GatedResidualMixFwdOp(self.config.rms_norm_eps)

    def mix(self, hidden_states):
        joint = self._tile_joint
        if (
            joint is None
            or hidden_states.shape != (1, self.hyper_hidden_size)
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device != joint.device
            or not hidden_states.is_contiguous()
        ):
            return super().mix(hidden_states)
        mixed, injection = self._tile_mix(
            hidden_states,
            self.hc_norm.weight.view(self.hc_count, self.hidden_size),
            joint,
            self.input_mix_weight_up.weight,
        )
        self.tile_calls += 1
        return hidden_states, mixed, injection
