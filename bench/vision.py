"""Run Qwen3.8-27B image requests in separate native and plugin processes."""

import argparse
import json
from pathlib import Path


def main():
    import numpy as np
    from PIL import Image
    from vllm import LLM, SamplingParams

    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("dest", type=Path)
    p.add_argument(
        "mode",
        choices=("native", "patch", "vision", "rotary", "patch+vision", "patch+rotary+vision"),
    )
    args = p.parse_args()
    if args.mode != "native":
        from tileops_vllm import runtime, select

        select(*args.mode.split("+"))
    else:
        from importlib.metadata import entry_points

        if any(
            ep.value == "tileops_vllm:register" for ep in entry_points(group="vllm.general_plugins")
        ):
            p.error("Run native in a clean environment without the plugin")

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        enforce_eager=True,
        seed=0,
        max_model_len=2048,
        max_num_seqs=4,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.70,
        enable_prefix_caching=False,
        num_gpu_blocks_override=128,
        skip_mm_profiling=True,
        mm_processor_cache_gb=0,
        limit_mm_per_prompt={"image": 2, "video": 0},
        attention_config={"backend": "FLASH_ATTN"},
        additional_config={"gdn_prefill_backend": "triton"},
    )

    def image(h, w, r):
        a, b = np.indices((h, w))
        return Image.fromarray(np.stack([a + r, b + 3 * r, (a + b) // 2], axis=2).astype(np.uint8))

    cases = [[image(256, 256, 0)], [image(128, 256, 5), image(256, 256, 30)], [image(512, 512, 50)]]
    results = []
    args.dest.mkdir(exist_ok=True, parents=True)
    for images in cases:
        if args.mode != "native":
            runtime.configure(args.mode, True)
        marker = "<|vision_start|><|image_pad|><|vision_end|>"
        prompt = (
            "<|im_start|>user\n"
            + marker * len(images)
            + "Describe the colors briefly.<|im_end|>\n<|im_start|>assistant\n"
        )
        out = llm.generate(
            [{"prompt": prompt, "multi_modal_data": {"image": images}}],
            SamplingParams(temperature=0, max_tokens=6, ignore_eos=True, logprobs=1),
            use_tqdm=False,
        )[0]
        o = out.outputs[0]
        row = {
            "ids": list(o.token_ids),
            "prompt_len": len(out.prompt_token_ids),
            "logp": [step[k].logprob for k, step in zip(o.token_ids, o.logprobs, strict=True)],
        }
        if args.mode != "native":
            row["coverage"] = runtime.configure(args.mode, False)
            calls = row["coverage"]["calls"]
            if "rotary" in args.mode and calls.get("rotary/y") != 27:
                raise RuntimeError(f"Expected all 27 visual rotations, got {calls}")
            if "patch" in args.mode and calls.get("patch/y") != 1:
                raise RuntimeError(f"Expected one patch projection, got {calls}")
            if "vision" in args.mode and calls.get(f"vision/{len(images)}") != 27:
                raise RuntimeError(f"Expected all 27 visual layers, got {calls}")
        print("RESULT", row, flush=True)
        results.append(row)
        (args.dest / (args.mode + ".json")).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
