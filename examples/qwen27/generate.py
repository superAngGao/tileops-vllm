"""Generate text using the installed general plugin with optional dense 27B model fusion."""

import argparse

from vllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local Qwen3.8-27B checkpoint directory")
    parser.add_argument("prompt", nargs="?", default="请用一句话解释 KV Cache 的作用。")
    parser.add_argument(
        "--model-plugin",
        action="store_true",
        help="Enable the 27B model path. At least 2048 scheduled rows trigger MLP fusion.",
    )
    args = parser.parse_args()
    options = {}
    if args.model_plugin:
        from tileops_vllm.models import qwen27_overrides

        options["model_class_overrides"] = qwen27_overrides()

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        language_model_only=True,
        max_model_len=4224 if args.model_plugin else 1024,
        max_num_seqs=4,
        max_num_batched_tokens=4096 if args.model_plugin else 1024,
        gpu_memory_utilization=0.70,
        enable_prefix_caching=False,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 3, 4],
        },
        attention_config={"backend": "CUSTOM"},
        additional_config={"tileops_profile": "qwen27-text", "gdn_prefill_backend": "triton"},
        **options,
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
