"""Compare standalone HC calls on real Flash-Next weights and synthetic inputs."""

import argparse
import json
import tempfile
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.models.qwen4_exp.nvidia.hyperconnection import HyperConnectionConfig

from tileops_vllm_nv.models.qwen3_8_flash_next.layers import TileGatedResidual


def load_layer(root, files, index):
    def load(name):
        key = f"model.language_model.layers.{index}.attn_hyper_connection.{name}.weight"
        with safe_open(root / files[key], framework="pt", device="cuda") as f:
            return f.get_tensor(key)

    config = HyperConnectionConfig(
        hc_count=4, hc_lowrank=320, hc_per_branch_norm=True, hidden_size=2560
    )
    with torch.device("cuda"):
        layer = TileGatedResidual(config, prefix=f"layers.{index}.attn_hyper_connection")
    layer.hc_norm.weight.copy_(load("hc_norm").flatten())
    layer.input_mix_weight_up.weight.copy_(load("input_mix_weight_up"))
    packed = layer.input_mix_weight_down_block_inject.weight
    packed[:320].copy_(load("input_mix_weight_down"))
    packed[320:324].copy_(load("block_inject_weight"))
    layer.prepare()
    return layer


def time_us(fn):
    for _ in range(8):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(100):
        fn()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 10


def measure(layer):
    native = super(TileGatedResidual, layer).mix
    errors, cosines = [], []
    for _ in range(16):
        x = torch.randn(1, 10240, dtype=torch.bfloat16, device="cuda")
        ref, y0, z0 = native(x)
        out, y1, z1 = layer.mix(x)
        assert ref is x and out is x
        branch = torch.randn_like(y0)
        a = layer.combine(x.clone(), branch, z0)
        b = layer.combine(x.clone(), branch, z1)
        errors.append([float((u - v).abs().max()) for u, v in ((y0, y1), (z0, z1), (a, b))])
        cosines.append(float(torch.nn.functional.cosine_similarity(y0.float(), y1.float())))
    assert layer.tile_calls == 16
    results = {
        "max_abs_mix_logits_combined": [max(col) for col in zip(*errors)],
        "min_mix_cosine": min(cosines),
    }
    for name, method in [("native", native), ("tileops", layer.mix)]:
        results[name + "_eager_us"] = median(time_us(lambda: method(x)) for _ in range(3))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = method(x)
        results[name + "_graph_us"] = median(time_us(graph.replay) for _ in range(3))
        del graph, outputs
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    root = parser.parse_args().model
    files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    torch.manual_seed(2026)
    with (
        tempfile.TemporaryDirectory() as tmp,
        set_current_vllm_config(VllmConfig()),
        torch.inference_mode(),
    ):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=(Path(tmp) / "dist").as_uri(),
        )
        initialize_model_parallel()
        try:
            for i in (0, 1):
                print(json.dumps({"layer": i, **measure(load_layer(root, files, i))}))
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


if __name__ == "__main__":
    main()
