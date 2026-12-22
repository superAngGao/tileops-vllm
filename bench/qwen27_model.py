"""Run one isolated 27B benchmark arm. See examples/qwen27/README.md."""

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from statistics import median


def prompt(tokenizer, length, seed):
    rng = random.Random(8100 + seed)
    towns = [
        "苏州",
        "成都",
        "深圳",
        "宁波",
        "西安",
        "兰州",
        "泉州",
        "大连",
        "海口",
        "青岛",
        "北京",
        "海宁",
        "长沙",
    ]
    records = []
    for i in range(300):
        a, b = rng.sample(towns, 2)
        records.append(
            f"第{i + 1}单，{a}发往{b}，货物{rng.randrange(12, 87)}箱，单箱重{rng.randrange(2, 21)}千克。"
        )

    def enc(s):
        return tokenizer.encode(s, add_special_tokens=False)

    header = enc("请分析这些运输记录。\n")
    tail = enc("\n请给出前五单的起止城市、箱数和总重量，再介绍一套适合这个运输网络的调度方案。\n")
    body = enc("\n".join(records))
    tokens = header + body[: length - len(header) - len(tail)] + tail
    assert len(tokens) == length
    return tokens


def hits(llm, mode):
    (tree,) = llm.collective_rpc("get_model_inspection")
    found = re.search(r"tile27_layers=(\d+),tile27_calls=(\d+)", tree)
    if mode != "model":
        assert not found and "Qwen3_5ForConditionalGeneration" in tree, tree[:300]
        return 0
    assert found and int(found[1]) == 64 and "TileOpsQwen27ForConditionalGeneration" in tree, tree[
        :600
    ]
    return int(found[2])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["native", "oot", "model"])
    p.add_argument("out")
    p.add_argument("--model", default="/model")
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    if Path(args.out).exists():
        p.error("choose a new output file")
    os.environ["VLLM_PLUGINS"] = "" if args.mode == "native" else "tileops"
    from vllm import LLM, SamplingParams

    config = dict(
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=4224,
        max_num_batched_tokens=4096,
        max_num_seqs=1,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.55,
        kv_cache_memory_bytes=2 * 1024**3,
        disable_log_stats=False,
        seed=0,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1],
        },
        attention_config={"backend": "FLASH_ATTN" if args.mode == "native" else "CUSTOM"},
        additional_config={"gdn_prefill_backend": "triton"},
    )
    if args.mode != "native":
        config["additional_config"]["tileops_profile"] = "qwen27-text"
    if args.mode == "model":
        from tileops_vllm.models import qwen27_overrides

        config["model_class_overrides"] = qwen27_overrides()
    print("CONFIG", config, flush=True)
    llm = LLM(model=args.model, **config)
    tokenizer = llm.get_tokenizer()

    def step(n, seed, k):
        ids = prompt(tokenizer, n, seed)
        sampling = SamplingParams(temperature=0, max_tokens=k, ignore_eos=True, detokenize=False)
        t = time.perf_counter()
        req = llm.generate([{"prompt_token_ids": ids}], sampling, use_tqdm=False)[0]
        wall = time.perf_counter() - t
        m = req.metrics
        out = list(req.outputs[0].token_ids)
        assert list(req.prompt_token_ids) == ids and len(out) == k
        assert (
            not getattr(req, "num_cached_tokens", 0)
            and not m.num_preemptions
            and not m.is_corrupted
        )
        prefill = m.first_token_ts - m.scheduled_ts
        decode = m.last_token_ts - m.first_token_ts
        assert 0 < prefill <= wall + 0.1 and decode > 0, m
        return dict(
            mode=args.mode,
            n=n,
            seed=seed,
            prompt_hash=hashlib.sha256(str(ids).encode()).hexdigest(),
            ids=out,
            prefill_ms=1000 * prefill,
            ttft_ms=1000 * m.first_token_latency,
            decode_ms=1000 * decode / (k - 1),
            decode_tps=(k - 1) / decode,
            wall_ms=1000 * wall,
            cache_hits=getattr(req, "num_cached_tokens", None),
        )

    lengths = [512, 2048, 4096]
    # Warm up any lazy initialization before checking the call deltas.
    step(4096, 101, 4)
    count = hits(llm, args.mode)
    for n in [4096, 512, 2048]:
        r = step(n, 100, 12)
        if args.mode == "model":
            current = hits(llm, args.mode)
            assert current - count == (64 if n >= 2048 else 0), (n, count, current)
            count = current
        print("WARM", n, r["prefill_ms"], r["decode_ms"], flush=True)
    before = hits(llm, args.mode)
    print("BEFORE", before, flush=True)
    rows = []
    with Path(args.out).open("x") as f:
        for seed in range(args.repeats):
            j = seed % len(lengths)
            for n in lengths[j:] + lengths[:j]:
                row = step(n, seed, 128)
                rows.append(row)
                print(json.dumps(row), file=f, flush=True)
                print(
                    "ROW",
                    seed,
                    n,
                    *(
                        f"{row[k]:.3f}"
                        for k in ["prefill_ms", "ttft_ms", "decode_ms", "decode_tps", "wall_ms"]
                    ),
                    flush=True,
                )
    after = hits(llm, args.mode)
    print("AFTER", after, flush=True)
    if args.mode == "model":
        assert after - before == 64 * 2 * args.repeats, (before, after)
    for n in lengths:
        print(
            "MEDIAN",
            n,
            {
                k: round(median(r[k] for r in rows if r["n"] == n), 3)
                for k in ["prefill_ms", "ttft_ms", "decode_ms", "decode_tps", "wall_ms"]
            },
        )
    print("DONE", args.mode, flush=True)


if __name__ == "__main__":
    main()
