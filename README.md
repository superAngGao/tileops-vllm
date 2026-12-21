# TileOPs for vLLM

Experimental operator adapters for Qwen3.8-27B on a single H200. The wheel exposes a
`vllm.general_plugins` entry point. vLLM loads it before constructing its own model.
No model registration, worker subclass, checkpoint conversion or `TILEOPS=1` switch is required.

[H200 results and limitations](REPORT.md) · [CUPTI profile](PROFILE.md) · [Adapter code](tileops_vllm/adapters.py) · [Paged GQA](tileops_vllm/attention.py)

[Operator map and proposed changes](ops/README.md) · [Layout risks and recommended changes](ops/BOUNDARIES.md) · [Local verification](ops/PROGRESS.md) · [Historical GDN patch](patches/tileops.patch)

## Scope

The release target covers all entries in the [operator map](ops/README.md).
This experimental wheel implements a subset. The [current validation plan](ops/NEXT.md)
limits performance and integration measurements to Qwen3.8-27B text.

The tested target uses the `qwen3_5_text` config, hidden size 5120, BF16 weights, TP1,
PP1, text only and no quantization. The 64 dense blocks include 48 GDN and 16 GQA
blocks. There are no routed experts, so this experiment has no MoE coverage.
Use a dedicated process for the experiment. Production serving, speculative decoding,
training, prefix caching, distributed execution, long contexts and torch.compile
have not been validated.

| Group | vLLM hook | Scope | Checklist IDs |
| --- | --- | --- | --- |
| `gemm` | MergedColumnParallelLinear and RowParallelLinear OOT | Gate/up and down BF16 GEMMs | L01, L02 |
| `proj` | MergedColumnParallelLinear, QKVParallelLinear and RowParallelLinear OOT | GDN QKVZ, GQA QKV and both output projections | L03, L04, L05, L06 |
| `gdn` | ChunkGatedDeltaRule OOT | Opt-in packed prefill with FP32 gates and native device offsets. Requires the local TileOPs WY solver | C26 |
| `decode` | QwenGatedDeltaNetAttention OOT | Packed non-speculative recurrence. Requires a TileOPs build supporting direct padded state updates | D01 |
| `decode+conv` | Same decode OOT | Adds BF16 product rounding and pitched convolution history. Unsupported layouts use native convolution | D01, D02 |
| `gqa` | CUSTOM backend extending FlashAttention | Upstream TileOPs reads physical pages directly | A01 |
| `silu` | SiluAndMul OOT | Opt-in SwiGLU probe | C02 |
| `norm` | GemmaRMSNorm OOT | Opt-in zero-centered RMSNorm probe | C11 |
| `embedding` | VocabParallelEmbedding OOT | Text token lookup with contiguous int32 IDs and the original BF16 table | E01 |

Use `select("embedding")` before constructing the single-process LLM to test
the embedding route alone. It reads vLLM's validated text IDs directly. The
guard requires a contiguous 248320 × 5120 table, the unquantized TP1 method
and no LoRA or speculative decoding. The LM head and weight loader stay native.
The default selection is unchanged. See [E01 validation](ops/EMBEDDING.md) for
lookup latency and end-to-end throughput.

The linear adapters wrap the unquantized method on individual layers and leave the
native weight loader in place. Unsupported calls take the saved implementation. We
never retry an operation after mutating the convolution or recurrent cache. Kernel
errors surface to the caller. Without direct padded state support, decode falls
back before convolution. Use `select("gdn")` for prefill alone or
`select("gdn", "decode", "conv")` to include the two decode stages. The
prefill adapter requires pre-normalized Q/K, FP32 gates and state, packed
BF16 inputs with 2–1024 tokens, one to four sequences and contiguous
int32 or int64 offsets. vLLM handles the gather and scatter of recurrent
state. Older builds and unsupported cases use native prefill. The historical
patch targets the pinned reproduction only. See [local verification](ops/PROGRESS.md).
Select the pointwise probes before model construction.

### Paged GQA

Use TileOPs with [#3417](https://github.com/tile-ai/TileOPs/pull/3417) merged.
Older builds can silently pack the entire KV pool. The adapter only changes reads.
vLLM still allocates pages and writes K/V through FlashAttention. For the supported
BF16 layout, transposing and splitting the cache produces two views. The reader
receives vLLM's original block table, including nonconsecutive physical IDs.
Unsupported layouts fall back to FlashAttention before invoking TileOPs.
The CUSTOM backend slot must be free. The original REPORT and PROFILE predate this change.

## Environment and installation

The tested stack is Linux x86-64, Python 3.12, driver 610.57.04,
PyTorch 2.14.0+cu132, TileLang 0.1.16, vLLM 0.35.0, and TileOPs commit
`a8c7e9ac391ac448aaa05ae2ce3baec8f03d3f78` for direct GQA and
`92e532a891e5df870cb5b29765bf578951c72b88` for embedding.
The benchmark uses the TileOPs CI image and overlays the pinned vLLM wheel with
`--no-deps`. This keeps the native and plugin stacks identical. Its preinstalled
dependencies differ from vLLM's declared pins, including TileLang. A clean
dependency-resolved PyPI installation has not been established. Use an isolated
environment and install TileOPs separately. The wheel does not bundle the kernels.

```bash
# Inside an environment with the tested vLLM and TileOPs runtime
python -m pip wheel --no-deps --no-build-isolation . -w dist
python -m pip install --no-deps dist/tileops_vllm-0.1.0.dev3+embedding-py3-none-any.whl
python -c "import tileops, vllm, tileops_vllm; print(vllm.__version__)"
```

The package registers automatically and defaults to `gemm` on eligible paths.
The benchmark uses a single-process offline engine for counters, selection and graph
replay instrumentation. To choose a combination, call `select` once before creating
the engine. Start a fresh process to change a captured combination.

```python
import os

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from tileops_vllm import select
from vllm import LLM, SamplingParams

select("gemm", "proj")
llm = LLM(
    model=os.environ["MODEL"],
    language_model_only=True,
    dtype="bfloat16",
    max_model_len=1024,
    max_num_seqs=4,
    max_num_batched_tokens=1024,
    gpu_memory_utilization=0.70,
    num_gpu_blocks_override=128,
    seed=0,
    enable_prefix_caching=False,
    enforce_eager=False,
    compilation_config={
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1, 2, 3, 4],
    },
    additional_config={"gdn_prefill_backend": "triton"},
    attention_config={"backend": "FLASH_ATTN"},
)
result = llm.chat(
    [{"role": "user", "content": "17 乘 23 等于多少？只回答数字。"}],
    sampling_params=SamplingParams(temperature=0, max_tokens=32),
    chat_template_kwargs={"enable_thinking": False},
)
print(result[0].outputs[0].text)
```

For GQA alone, use `select("gqa")` before constructing the engine and pass
`attention_config={"backend": "CUSTOM"}` to `LLM`. For a combined run, use
`select("gemm", "proj", "gqa")`. Check that the graph capture counters
`physical/N` and `gqa/N` match for each captured batch size N.
For eager, set `enforce_eager=True` and remove `compilation_config`.
A regular import alone does not register the OOT classes. The general plugin entry
point handles registration. An unsupported version or missing TileOPs can leave
vLLM using native kernels. Check coverage in any new environment.

## Reproduce the comparison

Give the container launcher the paths to a local checkpoint, TileOPs checkout and
official vLLM Linux wheel. It verifies the source revision and wheel SHA-256,
mounts the model read-only and installs the plugin in the candidate containers only.
Use an idle GPU assigned to you. The image requires access to the TileOPs runner registry.

```bash
export GPU=0 MODEL=/path/to/Qwen3.8-27B TILEOPS_SRC=/path/to/TileOPs
export WHEEL=/path/to/vllm-0.35.0-cp38-abi3-manylinux_2_28_x86_64.whl
all=gemm+proj+gdn+gqa+decode
bash bench/container.sh results/native native
bash bench/container.sh results/eager decode "$all" gemm+proj gemm proj gqa gdn --gqa
python bench/compare.py results/native/native.json results/eager/*.json

bash bench/container.sh results/graph-base native --graph --repeat 10
bash bench/container.sh results/embedding embedding --graph --repeat 15
bash bench/container.sh results/graph gemm+proj --graph --repeat 10
bash bench/container.sh results/graph "$all" --graph --gqa --repeat 10
bash bench/container.sh results/graph decode --graph
bash bench/container.sh results/graph gqa --graph --gqa
python bench/compare.py results/graph-base/native.json results/graph/*.json
python -m unittest discover -s tests
```

The same arguments work with `python bench/run.py "$MODEL" OUTPUT MODES...` inside
a prepared environment with `VLLM_ENABLE_V1_MULTIPROCESSING=0`. Use a separate
plugin-free environment for native. Results contain inputs, outputs, per-step chosen
log probabilities, graph evidence, operator samples and raw durations. Only compare
matching execution modes. A missing requested group or unverified graph raises an error.
