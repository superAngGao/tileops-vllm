"""Check a fresh multiprocess engine against native chat results without Python RPCs."""

import argparse
import json
from pathlib import Path


def main():
    from vllm import LLM, SamplingParams, envs

    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("native", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    if not envs.VLLM_ENABLE_V1_MULTIPROCESSING:
        p.error("Worker validation needs VLLM_ENABLE_V1_MULTIPROCESSING=1")
    baseline = json.loads(args.native.read_text(encoding="utf8"))
    rows = baseline["chat"]
    if baseline["mode"] != "native" or not baseline["graph"] or len(rows) != 8:
        p.error("Expected the 8-prompt native graph baseline from bench/run.py")
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        enforce_eager=False,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 3, 4],
        },
        language_model_only=True,
        max_model_len=1024,
        max_num_seqs=4,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.70,
        enable_prefix_caching=False,
        num_gpu_blocks_override=128,
        attention_config={"backend": "CUSTOM"},
        additional_config={"gdn_prefill_backend": "triton", "tileops_profile": "qwen27-text"},
    )
    tree = llm.collective_rpc("get_model_inspection")[0]
    for name in ("TileRecurrent", "TileLMHead", "TileAttention", "TileVocabEmbedding"):
        if name not in tree:
            raise RuntimeError(f"Worker did not construct {name}")
    results = []
    for start in (0, 4):
        group = rows[start : start + 4]
        outputs = llm.chat(
            [[{"role": "user", "content": row["prompt"]}] for row in group],
            sampling_params=SamplingParams(temperature=0, max_tokens=96, logprobs=2),
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        for ref, out in zip(group, outputs, strict=True):
            if ref["input_ids"] != list(out.prompt_token_ids):
                raise ValueError("Chat template or tokenizer changed")
            ids = list(out.outputs[0].token_ids)
            results.append({"ids": ids, "exact": ids == ref["ids"]})
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    args.dest.write_text(json.dumps(results, indent=2), encoding="utf8")
    matches = sum(row["exact"] for row in results)
    if matches != len(rows):
        raise RuntimeError(f"Only {matches}/{len(rows)} sequences matched")
    print(f"Matched {matches}/{len(rows)} sequences")


if __name__ == "__main__":
    main()
