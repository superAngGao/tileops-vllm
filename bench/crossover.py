"""Cross-check 27B latency by alternating complete requests in one disposable engine.

This diagnostic relies on private vLLM 0.35.0 capture internals. The package
never imports it. Use bench.run in separate processes for the clean native
comparison. Here "off" keeps the plugin installed and disables all groups.
"""

import argparse
import itertools
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch
import vllm
from vllm import LLM, SamplingParams, envs
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

from tileops_vllm import runtime, select


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--reverse", action="store_true", help="Reverse graph capture order")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--prefill", action="store_true", help="Add prefill to combined decode")
    comparison.add_argument(
        "--prefill-only", action="store_true", help="Compare prefill alone and with combined decode"
    )
    opts = parser.parse_args()
    if vllm.__version__ != "0.35.0" or envs.VLLM_ENABLE_V1_MULTIPROCESSING:
        parser.error("Use vLLM 0.35.0 with VLLM_ENABLE_V1_MULTIPROCESSING=0")
    if opts.dest.exists():
        parser.error("Choose a new output file")
    opts.dest.parent.mkdir(exist_ok=True, parents=True)
    if opts.prefill_only:
        modes = ("off", "gdn", "gdn+decode+conv")
    elif opts.prefill:
        modes = ("off", "decode+conv", "gdn+decode+conv")
    else:
        modes = ("off", "decode", "decode+conv")
    select(*modes[-1].split("+"))
    capture = CudaGraphManager.capture
    replay = CudaGraphManager.run_fullgraph
    variants = {}
    route = "off"
    batches = []
    events = [torch.cuda.Event(enable_timing=True) for _ in range(64)]
    for event in events:
        event.record()
    torch.cuda.synchronize()

    def capture_all(manager, *args, **kwargs):
        if manager._capture_mem_samples is not None:
            return capture(manager, *args, **kwargs)
        if variants:
            raise RuntimeError("Expected a single graph manager")
        for mode in reversed(modes) if opts.reverse else modes:
            manager.graphs = {}
            manager._graphs_captured = False
            runtime.configure(mode, False)
            runtime.captured.clear()
            runtime.probing = True
            try:
                capture(manager, *args, **kwargs)
            finally:
                runtime.probing = False
            if not manager.graphs:
                raise RuntimeError(f"Empty graph set for {mode}")
            variants[mode] = manager.graphs
            print("CAP", mode, len(manager.graphs), dict(runtime.captured))
            if "decode" in mode.split("+"):
                required = ["pooled", "direct_out"]
                if "conv" in mode:
                    required.append("conv")
                for size in range(1, 5):
                    count = runtime.captured[f"decode/{size}"]
                    if not count or any(
                        runtime.captured[f"{name}/{size}"] != count for name in required
                    ):
                        raise RuntimeError(f"Incomplete capture {mode} B{size}")

    def timed_replay(manager, desc):
        manager.graphs = variants[route]
        i = len(batches)
        if i >= 31:
            raise RuntimeError("More than 31 decode steps")
        events[1 + 2 * i].record()
        y = replay(manager, desc)
        events[2 + 2 * i].record()
        batches.append(desc.num_tokens)
        return y

    with (
        patch.object(CudaGraphManager, "capture", capture_all),
        patch.object(CudaGraphManager, "run_fullgraph", timed_replay),
    ):
        engine = LLM(
            model=opts.model,
            dtype="bfloat16",
            seed=0,
            language_model_only=True,
            max_model_len=1024,
            max_num_seqs=4,
            max_num_batched_tokens=1024,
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
            attention_config={"backend": "FLASH_ATTN"},
        )
        data = []
        params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
        for b in (1, 4):
            prompts = [
                {"prompt_token_ids": [100 + (i + j) % 300 for j in range(128)]} for i in range(b)
            ]
            expected = None
            for i, order in enumerate([modes, modes] + list(itertools.permutations(modes)) * 2):
                for route in order:
                    runtime.configure(route, i == 0 and "gdn" in route)
                    batches.clear()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    events[0].record()
                    res = engine.generate(prompts, params, use_tqdm=False)
                    events[-1].record()
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - start) * 1000
                    ids = [list(r.outputs[0].token_ids) for r in res]
                    if batches != [b] * 31 or len(ids) != b or any(len(x) != 32 for x in ids):
                        raise RuntimeError(f"Unexpected batch or graph replay for {route}")
                    if expected is None:
                        expected = ids
                    if expected != ids:
                        raise RuntimeError(f"Different greedy outputs for {route} B{b}")
                    if runtime.checking:
                        print("CHECK", b, route, runtime.calls, runtime.samples)
                        for key in ("y", "state", "gates/torch.float32", "offsets/torch.int32"):
                            if runtime.calls[f"gdn/{key}"] != 48:
                                raise RuntimeError(f"Missing prefill coverage for {key}")
                    if i < 2:
                        continue
                    # pre includes setup, prefill and sampling before the first graph.
                    data.append(
                        dict(
                            b=b,
                            round=i - 2,
                            mode=route,
                            elapsed=elapsed,
                            ids=ids,
                            pre=events[0].elapsed_time(events[1]),
                            graphs=sum(
                                events[j].elapsed_time(events[j + 1]) for j in range(1, 63, 2)
                            ),
                            gap=sum(events[j].elapsed_time(events[j + 1]) for j in range(2, 62, 2)),
                            end=events[62].elapsed_time(events[63]),
                        )
                    )
                opts.dest.write_text(json.dumps(data), encoding="utf8")
            for mode in modes:
                print(
                    "MED",
                    b,
                    mode,
                    *[
                        round(
                            statistics.median(
                                r[k] for r in data if r["b"] == b and r["mode"] == mode
                            ),
                            3,
                        )
                        for k in ("pre", "graphs", "gap", "end", "elapsed")
                    ],
                )


if __name__ == "__main__":
    run()
