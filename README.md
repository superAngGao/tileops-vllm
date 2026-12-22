# TileOPs for vLLM

[Flash-Next 模型接入](ops/FLASH_NEXT.md) · [Qwen3.8-27B 接入示例](examples/qwen27/README.md) · [Python 调用](examples/qwen27/generate.py) · [设计方案](ops/INTEGRATION.md)

## 模型级接入 · Qwen3.8-27B

在[算子级示例](examples/qwen27/README.md)中加 `--model-plugin`，显式选择 [27B 模型子类](tileops_vllm/models/qwen3_8/model.py)。单卡 BF16 纯文本推理时，MLP 一次收到至少 2048 行输入才尝试融合 Gate/Up 投影和 SiLU 乘法。短输入和常规解码沿用原有算子路径。安装包不会自动切换模型。

## 模型级接入 · Qwen3.8-Flash-Next

本分支新增 [Flash-Next 模型子类](tileops_vllm/models/qwen3_8_flash_next/model.py)，通过 vLLM 的 `model_class_overrides` 显式启用。默认启动时保留原生模型。当前接入首层和 PLE 层的单 token 四路残差混合，GDN、QSA、MoE 和缓存管理由 vLLM 执行。[接口与验证范围](ops/FLASH_NEXT.md)

双 H200、TP2、BF16 Eager 下，3 条短输入的 48 个输出 token 与原生一致。当前混合算子单测慢于原生，模型路径仅供验证。

## 从源码安装

在已安装 vLLM 0.35.0、兼容版 TileOPs 和 setuptools ≥ 68 的 Linux 环境中执行。Flash-Next 需要 `tileops.sequence_modeling.GatedResidualMixFwdOp`。

```bash
git clone --branch experiment/flash-next-model --single-branch https://github.com/superAngGao/tileops-vllm.git
cd tileops-vllm
python -m pip install --no-deps --no-build-isolation .
```

用两张空闲 H200 运行 [Flash-Next](examples/flash_next/generate.py)。请将路径改成本地完整权重目录。原生对照和模型插件各启一个独立进程。

```bash
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=30
python examples/flash_next/generate.py /path/to/Qwen3.8-Flash-Next --native
python examples/flash_next/generate.py /path/to/Qwen3.8-Flash-Next
```

## 算子级接入 · Qwen3.8-27B

```bash
python examples/qwen27/generate.py /path/to/Qwen3.8-27B
```

示例启用 `qwen27-text` 和 `CUSTOM` 注意力后端。实测环境为单张 H200、Python 3.12、BF16。完整 GDN 路径需要支持状态池和卷积历史更新的 TileOPs 实验构建，实际命中条件见[运行说明](examples/qwen27/README.md)。

## Qwen3.8-27B overview

Experimental operator adapters for Qwen3.8-27B on a single H200. The wheel exposes a
`vllm.general_plugins` entry point. vLLM loads it before constructing its own model.
No model registration, worker subclass, checkpoint conversion or `TILEOPS=1` switch is required.

[H200 results and limitations](REPORT.md) · [CUPTI profile](PROFILE.md) · [Adapter code](tileops_vllm/adapters/) · [Paged GQA](tileops_vllm/adapters/attention.py)

[Integration design (中文)](ops/INTEGRATION.md) · [Explicit paged GQA selection](ops/INTEGRATION.md#attention-explicit) · [Qwen 27B operator review](ops/QWEN_REVIEW.md) · [Flash-Next fusion strategy](ops/FLASH_NEXT.md)

[Operator map and proposed changes](ops/README.md) · [Layout risks and recommended changes](ops/BOUNDARIES.md) · [Local verification](ops/PROGRESS.md) · [Historical GDN patch](patches/tileops.patch)

## Scope

The release target covers all entries in the [operator map](ops/README.md).
This experimental wheel implements a subset. The [current validation plan](ops/NEXT.md)
uses Qwen3.8-27B text for throughput and the image encoder for correctness checks.

The tested target uses the `qwen3_5_text` config, hidden size 5120, BF16 weights, TP1,
PP1 and no quantization. The 64 dense blocks include 48 GDN and 16 GQA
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
| `ba` | MergedColumnParallelLinear OOT | Only the GDN in_proj_ba projection, including vLLM's existing stream selection | L07 |
| `head` | ParallelLMHead OOT | BF16 vocabulary projection, before logits processing and sampling | L08 |
| `gated` | QwenGatedDeltaNetAttention callback or RMSNormGated OOT | BF16 GDN SiLU gate after RMSNorm | C12 |
| `patch` | Conv3dLayer OOT | Single-position visual patch projection with GEMM and bias | C17 |
| `rotary` | ApplyRotaryEmb OOT | Visual Q/K rotation using the original cos and sin tables | C14 |
| `vision` | MMEncoderAttention OOT | Packed non-causal visual attention with one or two images | C27 |

Use `select("embedding")` before constructing the single-process LLM to test
the embedding route alone. It reads vLLM's validated text IDs directly. The
guard requires a contiguous 248320 × 5120 table, the unquantized TP1 method
and no LoRA or speculative decoding. The LM head is a separate group.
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

Paged GQA is opt-in. Select `CUSTOM` explicitly to keep vLLM’s native backend selection intact. See [paged GQA configuration](ops/INTEGRATION.md#attention-explicit).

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
python -m pip install --no-deps --no-build-isolation .
python -c "import tileops, vllm, tileops_vllm; print(vllm.__version__)"
```

### Default use

Start vLLM as usual in the compatible environment above. The general plugin
entry point runs automatically. No application import or `select()` call is
required. Only eligible MLP GEMMs are enabled by default, via the linear
PluggableLayer adapters. Standard engine settings may leave all calls native.

```python
from vllm import LLM

llm = LLM(model=model_path, dtype="bfloat16")
```

### Qwen3.8-27B experimental profile

Use `qwen27-text` for the tested text subset. It enables `gemm`, `proj`,
`embedding`, `head`, `gqa`, `gdn`, `decode` and `conv`. The broader
`qwen27` profile is experimental. It also enables BA, gated RMSNorm,
SwiGLU, the Gemma probe and eligible visual calls. One of eight greedy
chats diverged at token 5 with all text routes enabled.
The general plugin reads it at construction. No call to `select` is needed.
Choose `CUSTOM` only if the slot belongs to this plugin. Other backends keep
their own KV reads and writes. Use a dedicated process for comparisons.

```python
from vllm import LLM

llm = LLM(
    model=model_path,
    dtype="bfloat16",
    language_model_only=True,
    enforce_eager=True,
    max_model_len=1024,
    max_num_seqs=4,
    max_num_batched_tokens=1024,
    enable_prefix_caching=False,
    additional_config={"tileops_profile": "qwen27-text", "gdn_prefill_backend": "triton"},
    attention_config={"backend": "CUSTOM"},
)
```

The profile still checks dtype, layout and the model configuration. The
validation build includes local TileOPs changes for GDN. Check actual
coverage before comparing throughput. The profile does not claim a speedup.
The default remains limited to eligible MLP GEMMs.

For [the 27B comparisons](ops/QWEN_REVIEW.md) use a fresh single-process
engine for each run. Only the benchmark needs this setting. Install the
plugin after collecting native results in a separate environment.

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0
# Without the plugin
python bench/run.py /model baseline native --graph --repeat 7
python bench/vision.py /model images-native native
# With the plugin
python bench/run.py /model results qwen27-text --gqa --graph --repeat 7
python bench/compare.py baseline/native.json results/qwen27-text.json
python bench/vision.py /model images-plugin patch+rotary+vision
VLLM_ENABLE_V1_MULTIPROCESSING=1 python bench/worker.py /model baseline/native.json results/worker.json
```

### Optional single-process experiments

`select()` replaces the active groups for this process, including the default
`gemm` group. Leave the model profile unset when selecting individual groups.
Paged GQA requires a separate engine backend choice, described below.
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
