"""Compare identical BF16 requests, one GPU, eager TP1. Run in a fresh process."""

import argparse
import json
import statistics
import time
from pathlib import Path

PROMPTS = [
    "请只回答一个城市名：中国的首都是哪里？",
    "17 乘 23 等于多少？只回答数字。",
    "请把这句话翻译成英文，只输出译文：春天来了，花园里的花开了。",
    "用一句话解释为什么白天的天空是蓝色的。",
    "Write a Python function that returns the square of an integer. Return only the code.",
    "请续写两句短诗，第一句是：月光落在安静的湖面上。",
    "用不超过五十个汉字介绍大语言模型中 KV Cache 的用途。",
    "List three planets in order of increasing distance from the Sun, separated by commas.",
]


def control(worker, mode, check):
    from tileops_vllm import runtime

    return runtime.configure(mode, check)


def run():
    import vllm
    from vllm import LLM, SamplingParams

    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("dest", type=Path)
    p.add_argument("modes", nargs="+")
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--gqa", action="store_true")
    p.add_argument("--graph", action="store_true")
    p.add_argument(
        "--blocks", type=int, default=128, help="Physical block override for pool-size experiments"
    )
    p.add_argument("--cupti", action="store_true", help="Trace extra replays after timing")
    args = p.parse_args()
    if args.cupti and not args.graph:
        p.error("--cupti requires --graph")
    if args.repeat < 1:
        p.error("repeat must be positive")
    if "native" in args.modes:
        from importlib.metadata import entry_points

        if any(
            e.value == "tileops_vllm:register" for e in entry_points(group="vllm.general_plugins")
        ):
            p.error("Run native in a clean environment without tileops-vllm installed")
    if any("gqa" in m.split("+") for m in args.modes) and not args.gqa:
        p.error("GQA needs --gqa")
    if args.graph and len(args.modes) != 1:
        p.error("Each graph requires a fresh process and a single mode.")
    if "native" in args.modes and (args.gqa or len(args.modes) > 1):
        p.error("Use a separate native process without the plugin.")
    from vllm import envs

    if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
        p.error("Use VLLM_ENABLE_V1_MULTIPROCESSING=0 to inspect graph replay in process.")
    if args.modes[0] != "native":
        from tileops_vllm import runtime, select

        select(*args.modes[0].split("+"))
        runtime.probing = args.graph
    compilation = {}
    replays = []
    if args.graph:
        from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

        replay = CudaGraphManager.run_fullgraph

        def counted(self, desc):
            result = replay(self, desc)
            replays.append(desc.num_tokens)
            return result

        CudaGraphManager.run_fullgraph = counted
        compilation = {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 3, 4],
        }
    args.dest.mkdir(parents=True, exist_ok=True)
    print("VERSION", vllm.__version__, flush=True)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        language_model_only=True,
        enforce_eager=not args.graph,
        compilation_config=compilation,
        seed=0,
        max_model_len=1024,
        max_num_seqs=4,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.70,
        enable_prefix_caching=False,
        num_gpu_blocks_override=args.blocks,
        attention_config={"backend": "CUSTOM" if args.gqa else "FLASH_ATTN"},
        additional_config={"gdn_prefill_backend": "triton"},
    )
    tree = llm.collective_rpc("get_model_inspection")[0]
    (args.dest / "tree.txt").write_text(tree)
    print("READY", tree[:80], flush=True)

    def requests(batch):
        return [
            {"prompt_token_ids": [100 + (i + j) % 300 for j in range(128)]} for i in range(batch)
        ]

    def chat():
        rows = []
        for group in (PROMPTS[:4], PROMPTS[4:]):
            outputs = llm.chat(
                [[{"role": "user", "content": p}] for p in group],
                sampling_params=SamplingParams(temperature=0, max_tokens=96, logprobs=2),
                chat_template_kwargs={"enable_thinking": False},
                use_tqdm=False,
            )
            for prompt, r in zip(group, outputs, strict=True):
                o = r.outputs[0]
                rows.append(
                    {
                        "prompt": prompt,
                        "input_ids": list(r.prompt_token_ids),
                        "ids": list(o.token_ids),
                        "text": o.text,
                        "finish": o.finish_reason,
                        "logp": [
                            step[k].logprob for k, step in zip(o.token_ids, o.logprobs, strict=True)
                        ],
                    }
                )
        return rows

    for mode in args.modes:
        plugin = mode != "native"
        print("START", mode, flush=True)
        if plugin:
            llm.collective_rpc(control, args=(mode, True))
            runtime.probing = False
        replays.clear()
        out = {
            "mode": mode,
            "version": vllm.__version__,
            "graph": args.graph,
            "blocks": args.blocks,
            "chat": chat(),
            "bench": {},
        }
        if args.graph:
            out["chat_replays"] = len(replays)
            print("REPLAY", len(replays), flush=True)
            if plugin:
                out["captured"] = dict(runtime.captured)
                print("CAPTURED", out["captured"], flush=True)
        if plugin:
            out["coverage"] = llm.collective_rpc(control, args=(mode, False))[0]
        path = args.dest / (mode + ".json")

        def save(path=path, out=out):
            path.write_text(json.dumps(out, indent=2, ensure_ascii=False))

        save()
        print("CHAT", mode, [x["text"][:24] for x in out["chat"]], out.get("coverage"), flush=True)
        for batch in (1, 4):
            params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
            prompts = requests(batch)
            times = []
            first = None
            for i in range(2 + args.repeat):
                replays.clear()
                start = time.perf_counter()
                res = llm.generate(prompts, params, use_tqdm=False)
                elapsed = time.perf_counter() - start
                if args.graph and (len(replays) < 31 or set(replays) != {batch}):
                    raise RuntimeError(f"Unexpected graph replays {replays}")
                ids = [list(r.outputs[0].token_ids) for r in res]
                assert len(ids) == batch and all(len(v) == 32 for v in ids)
                if first is None:
                    first = ids
                assert ids == first, "unstable greedy outputs"
                if i >= 2:
                    times.append(elapsed)
            median = statistics.median(times)
            out["bench"][str(batch)] = {
                "ids": first,
                "replays": len(replays),
                "seconds": times,
                "median_ms": median * 1000,
                "tokens_s": 32 * batch / median,
            }
            save()
            print(
                "BENCH",
                mode,
                batch,
                round(median * 1000, 2),
                round(32 * batch / median, 2),
                flush=True,
            )
        if args.cupti:
            import torch
            from tileops._utils import cupti

            def trace_replay(manager, desc):
                idx = len(replays)
                if idx not in (4, 11, 18, 25, 30):
                    return counted(manager, desc)
                torch.cuda.synchronize()
                trace = cupti.collect_repeats(lambda i: counted(manager, desc), 1, lambda i: None)
                rows = sorted(trace.kernels, key=lambda row: row["start_ns"])
                if trace.dropped or not rows:
                    raise RuntimeError(f"Invalid trace with {trace.dropped} dropped records")
                (args.dest / f"nodes-{desc.num_tokens}-{idx}.json").write_text(json.dumps(rows))
                print("TRACE", desc.num_tokens, idx, len(rows), trace.dropped, flush=True)

            CudaGraphManager.run_fullgraph = trace_replay
            try:
                for batch in (1, 4):
                    replays.clear()
                    res = llm.generate(requests(batch), params, use_tqdm=False)
                    ids = [list(r.outputs[0].token_ids) for r in res]
                    assert replays == [batch] * 31 and ids == out["bench"][str(batch)]["ids"]
                    (args.dest / f"ids-{batch}.json").write_text(json.dumps(ids))
            finally:
                CudaGraphManager.run_fullgraph = counted
        print("DONE", mode, flush=True)


if __name__ == "__main__":
    run()
