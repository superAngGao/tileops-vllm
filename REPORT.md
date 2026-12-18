# Qwen3.8-27B operator comparison on H200

Measured on 2026-12-18 with vLLM 0.35.0. Start with `gemm+proj` for single-request
decode graphs. At batch four its gain did not reproduce. Keep the native GDN and
paged KV paths as the performance baseline. [Raw timing series, coverage and numerical samples](bench/h200.json)
are included.

## Setup

* Checkpoint `Qwen/Qwen3.8-27B`, revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. One H200 per run, BF16, TP1, offline text generation, seed 0. We used the same image and vLLM wheel on both sides. See [the environment notes](README.md#environment-and-installation) for dependency mismatches.
* The native process had no plugin. Both variants used FlashAttention 3 cache writes, Triton GDN prefill as the native reference, no prefix caching and no torch.compile. Each pair used the same physical GPU. Eager and graph runs used separate baselines.
* Throughput is total generated tokens divided by median wall time for a complete `LLM.generate` call, including prefill and scheduling. B1 and B4 use one or four 128-token inputs, each generating exactly 32 tokens. Two warmups precede five timed trials unless marked 10. Startup, graph capture and correctness checks are excluded. These are short offline workloads. They do not measure time to first token, pure decode latency or server throughput under load.
* CUDA Graph used `FULL_DECODE_ONLY` with sizes 1–4. Each timed request batch was checked for 31 successful full-graph replays at the expected batch size. The first output comes from prefill. We counted calls during capture separately from Python calls during generation.

## CUDA Graph

Each change is relative to its own native row. Values are aggregate output tokens per second.

| Series | Kernels | B1 | B4 |
| --- | --- | ---: | ---: |
| Initial | Native | 59.82 | 230.27 |
| Initial | GEMM + projections | 62.58 (+4.6%) | 247.31 (+7.4%) |
| Initial | All five groups | 60.55 (+1.2%) | 189.49 (−17.7%) |
| Repeat, 10 trials | Native | 64.26 | 246.71 |
| Repeat, 10 trials | GEMM + projections | 67.95 (+5.7%) | 245.54 (−0.5%) |
| Repeat, 10 trials | All five groups | 60.71 (−5.5%) | 189.81 (−23.1%) |
| Isolated operators | Native | 62.80 | 241.46 |
| Isolated operators | GDN decode | 58.03 (−7.6%) | 204.94 (−15.1%) |
| Isolated operators | Paged GQA | 55.26 (−12.0%) | 204.53 (−15.3%) |

The first linear-only prototype intercepted the internal GEMM function. The repeat
wraps the unquantized method's `apply` to preserve native weight processing and
fallback. Both rounds used the same TileOPs GEMM kernels. The native baseline
also varied across runs, so small differences should be treated cautiously.

## Eager

| Kernels | B1 | B4 | Exact chats |
| --- | ---: | ---: | ---: |
| Native | 39.56 | 156.91 | 8/8 |
| MLP GEMM | 30.32 | 121.93 | 8/8 |
| Projections | 29.54 | 118.94 | 8/8 |
| GEMM + projections | 27.42 | 110.77 | 8/8 |
| GDN prefill | 39.00 | 157.64 | 7/8 |
| GDN decode | 25.35 | 95.75 | 8/8 |
| Paged GQA | 35.58 | 140.45 | 8/8 |
| All five groups | 20.19 | 77.83 | 8/8 |

## Correctness and boundaries

Greedy generation used eight Chinese and English prompts with thinking disabled,
covering factual QA, arithmetic, translation, explanation, code and creative writing.
The native chat set produced 126 tokens. All graph candidates matched the 126 tokens exactly. All 13 candidate runs also matched the five fixed-length sequences, or 160 tokens per run.

GDN prefill alone first differed on token 5 of the poem. The native answer began
“风轻轻揉碎了银色的梦” and the candidate began “风轻轻揉碎了满池的碎银”.
GDN prefill casts gates to BF16 and uses different accumulation kernels. The test
does not isolate the cause of the difference. Matching tokens on this small set
does not imply identical logits or preserved task accuracy. Chosen-token log
probabilities are compared only on matching prefixes.

During all-group eager chat the adapters recorded 7,936 MLP calls, 7,936 projection
calls, 96 GDN prefill calls, 2,880 recurrent decode calls, and 32 GQA prefill plus
960 GQA decode calls. We compare the first output for each diagnostic key against
the original on the same inputs. The isolated GDN prefill output and final state
had relative L2 errors of 0.00289 and 0.00287. For recurrent decode they were
6.99e−11 and 5.80e−8 after reserving slot zero in the reference. Paged GQA
measured 4.62e−6 on prefill and zero on the sampled decode. These are samples,
not worst-case bounds. TileLang emitted a buffer-initialization warning while
compiling the GDN prefill block solve, another reason to keep that path experimental.

The first performance work should target direct access to vLLM's padded state
pool and page layout. Current adapters gather/scatter state and copy pages.
The isolated timings include all adapter work. A GPU profile is needed to assign
time to individual kernels or copies. This dense checkpoint cannot exercise MoE.
