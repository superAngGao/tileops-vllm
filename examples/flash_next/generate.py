"""Run native and TileOPs in separate processes. Compare token IDs, including EOS."""

import argparse
import json
import re

from vllm import LLM, SamplingParams

from tileops_vllm_nv.models import flash_next_overrides


def hits(llm):
    workers = []
    for tree in llm.collective_rpc("get_model_inspection"):
        match = re.search(r"tile_mix_calls=\[([0-9:,]+)\]", tree)
        if not match:
            raise RuntimeError("No eligible Flash-Next mix layers found in worker")
        workers.append(
            {int(k): int(v) for k, v in (entry.split(":") for entry in match[1].split(","))}
        )
    return workers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Qwen3.8-Flash-Next checkpoint directory")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--prompt", action="append")
    args = parser.parse_args()
    llm = LLM(
        model=args.model,
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=2,
        enforce_eager=True,
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=1,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.95,
        engram_config={"disk_offload": True},
        model_class_overrides={} if args.native else flash_next_overrides(),
    )
    if not args.native:
        before = hits(llm)
    prompts = args.prompt or [
        "What is 17 times 23?",
        "用一句话介绍北京。",
        "The capital of Japan is",
    ]
    for prompt in prompts:
        item = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=16), use_tqdm=False)[
            0
        ].outputs[0]
        print("TOKENS", json.dumps(list(item.token_ids)), item.text, flush=True)
    if not args.native:
        after = hits(llm)
        print("Standalone mix calls per worker before and after generation", before, after)
        if not after or any(
            not end or any(end[i] <= start[i] for i in end)
            for start, end in zip(before, after, strict=True)
        ):
            raise RuntimeError("No TileOPs mix observed on at least one selected layer")


if __name__ == "__main__":
    main()
