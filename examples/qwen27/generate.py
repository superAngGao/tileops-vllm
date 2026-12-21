"""Generate text using the installed general plugin and vLLM's built-in Qwen model."""

import argparse

from vllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local Qwen3.8-27B checkpoint directory")
    parser.add_argument("prompt", nargs="?", default="请用一句话解释 KV Cache 的作用。")
    args = parser.parse_args()

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        language_model_only=True,
        max_model_len=1024,
        max_num_seqs=4,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.70,
        enable_prefix_caching=False,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 3, 4],
        },
        attention_config={"backend": "CUSTOM"},
        additional_config={"tileops_profile": "qwen27-text", "gdn_prefill_backend": "triton"},
    )
    result = llm.chat(
        [{"role": "user", "content": args.prompt}],
        sampling_params=SamplingParams(temperature=0, max_tokens=96),
        chat_template_kwargs={"enable_thinking": False},
        use_tqdm=False,
    )
    print(result[0].outputs[0].text)


if __name__ == "__main__":
    main()
