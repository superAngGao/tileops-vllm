"""Profile individual CUDA Graph replays of an already-warm vLLM engine with TileOPs CUPTI."""

import argparse
import json
from importlib.metadata import entry_points
from pathlib import Path

import torch
from tileops._utils import cupti
from vllm import LLM, SamplingParams, envs
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("out")
parser.add_argument(
    "mode",
    choices=["native", "gemm+proj", "gqa+decode", "decode", "decode+conv", "gqa", "embedding"],
)
parser.add_argument(
    "--long", action="store_true", help="4096 prompt tokens, B1 only, include first decode"
)
args = parser.parse_args()
model, out, mode = args.model, args.out, args.mode
length = 4096 if args.long else 128
sample_steps = (0, 4, 11, 18, 25, 30) if args.long else (4, 11, 18, 25, 30)
dest = Path(out)
dest.mkdir(parents=True, exist_ok=True)
if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
    raise RuntimeError("Set VLLM_ENABLE_V1_MULTIPROCESSING=0 for in-process measurement")
if mode == "native" and any(
    p.value == "tileops_vllm:register" for p in entry_points(group="vllm.general_plugins")
):
    raise RuntimeError("Use a clean environment for native")
orig = CudaGraphManager.run_fullgraph
steps = []
tracing = False


def prof(self, desc):
    if not tracing:
        return orig(self, desc)
    idx = len(steps)
    steps.append(desc.num_tokens)
    if idx not in sample_steps:
        return orig(self, desc)
    torch.cuda.synchronize()
    trace = cupti.collect_repeats(lambda i: orig(self, desc), 1, lambda i: None)
    rows = sorted(trace.kernels, key=lambda row: row["start_ns"])
    if not rows or trace.dropped != 0:
        raise RuntimeError(f"Trace invalid {len(rows)} records, dropped={trace.dropped}")
    print(
        "PROF",
        mode,
        desc.num_tokens,
        idx,
        len(rows),
        trace.dropped,
        round((max(r["end_ns"] for r in rows) - rows[0]["start_ns"]) / 1e6, 4),
        flush=True,
    )
    (dest / f"nodes-{desc.num_tokens}-{idx}.json").write_text(json.dumps(rows))


CudaGraphManager.run_fullgraph = prof
if mode != "native":
    from tileops_vllm import runtime, select

    select(*mode.split("+"))
    runtime.probing = True
engine = LLM(
    model=model,
    dtype="bfloat16",
    language_model_only=True,
    seed=0,
    max_model_len=4128 if args.long else 1024,
    max_num_seqs=4,
    max_num_batched_tokens=4096 if args.long else 1024,
    gpu_memory_utilization=0.7,
    enable_prefix_caching=False,
    num_gpu_blocks_override=128,
    enforce_eager=False,
    compilation_config={
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1, 2, 3, 4],
    },
    additional_config={"gdn_prefill_backend": "triton"},
    attention_config={"backend": "CUSTOM" if "gqa" in mode else "FLASH_ATTN"},
)
if mode != "native":
    runtime.probing = False
    print("CAPTURED", runtime.captured, flush=True)
for n in [1] if args.long else [1, 4]:
    prompts = [{"prompt_token_ids": [100 + (i + j) % 300 for j in range(length)]} for i in range(n)]
    params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)

    def generate(prompts=prompts, params=params):
        res = engine.generate(prompts, params, use_tqdm=False)
        return [list(r.outputs[0].token_ids) for r in res]

    warm = generate()
    assert generate() == warm
    steps.clear()
    tracing = True
    got = generate()
    tracing = False
    assert got == warm and steps == [n] * 31
    (dest / f"ids-{n}.json").write_text(json.dumps(got))
print("DONE", mode, flush=True)
