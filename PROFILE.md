# Where the decode time goes

The 27B adapter spends most of its attention time staging data. The short-context
B4 GQA math also takes slightly longer than FA3. Both findings are compatible with
the faster TileOPs result in the long-context nightly case.

## What the nightly run timed

The [December 18 run in Shanghai time](https://github.com/tile-ai/TileOPs/actions/runs/50095409126)
used H200, PyTorch 2.14.0+cu132 and TileLang 0.1.16. Values below are medians from
`bench_results.xml` in artifact `tileops_benchmark_50095409126`, in microseconds.
The [timing loop](https://github.com/tile-ai/TileOPs/blob/1d3ce31f08af520788350a8fc8b130d227403592/benchmarks/timing.py)
flushes L2 before a sample. The [reporting code](https://github.com/tile-ai/TileOPs/blob/1d3ce31f08af520788350a8fc8b130d227403592/benchmarks/api.py)
uses device busy time, the union of GPU activity intervals. The latency metric
includes gaps. For example, GQA decode shows 10.975 µs busy versus 12.928 µs latency.

| Nightly case | TileOPs busy | Competitor busy |
| --- | ---: | ---: |
| [Qwen3.8 GQA decode, B1, 4,097 cached tokens, page size 64](https://github.com/tile-ai/TileOPs/blob/1d3ce31f08af520788350a8fc8b130d227403592/src/tileops/manifest/spec/attention.yaml#L323) | 10.975 | FA3 21.585 |
| [Qwen3.8 GQA prefill, 4,096 tokens](https://github.com/tile-ai/TileOPs/blob/1d3ce31f08af520788350a8fc8b130d227403592/src/tileops/manifest/spec/attention.yaml#L322) | 330.499 | FA3 355.922 |
| [Qwen3.8 down projection, M=1](https://github.com/tile-ai/TileOPs/blob/1d3ce31f08af520788350a8fc8b130d227403592/src/tileops/manifest/spec/gemm.yaml#L55) | 41.536 | torch-cuBLAS 47.105 |
| [Qwen3.6-27B GDN pool, B64](https://github.com/tile-ai/TileOPs/blob/1d3ce31f08af520788350a8fc8b130d227403592/src/tileops/manifest/spec/linear_attention.yaml#L207) | 99.360 | vLLM 100.800 |

The last row is a related shape from a different checkpoint. The native vLLM
implementation accesses the state pool directly. Comparing to FLA at 485.441 µs
instead would overstate the gain over vLLM. See the [baseline preparation](https://github.com/tile-ai/TileOPs/blob/1d3ce31f08af520788350a8fc8b130d227403592/benchmarks/ops/bench_gdn.py#L270-L326).

## Inside the vLLM graph

We used the same Qwen3.8-27B engine configuration as the [offline comparison](REPORT.md).
The graph trace covers 128 input tokens followed by 32 output tokens, with
832-token KV pages. No forced cache eviction was applied between layers. We
instrumented full decode graph replays 5, 12, 19, 26 and 31 after two warmup
requests. TileOPs CUPTI recorded zero dropped events. [The summary](bench/replay.json)
uses the median across five replays of each replay's mean per-layer busy time.
It also records full-graph spans. The profiled outputs matched native for all 160
generated tokens in each configuration.

| Operator | Batch | Native path µs | TileOPs math µs | Other work µs | TileOPs path µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| GQA | 1 | 10.39 | 6.06 | 43.17 | 49.18 |
| GQA | 4 | 10.87 | 11.48 | 141.71 | 153.22 |
| GDN | 1 | 3.33 | 2.71 | 18.31 | 21.03 |
| GDN | 4 | 7.58 | 5.63 | 47.74 | 53.37 |

The GQA region starts after the cache write and ends before output gating.
The GDN region starts after causal convolution and ends before gated normalization.
Each graph contains 16 and 48 such regions, respectively. Other work is the
path busy time less core kernel busy time, including GPU indexing, layout, state
handling and output copies. In B4, `indexSelect` alone accounted for 98.80 µs
per GQA layer and 14.23 µs per GDN layer. These figures are measured on the GPU.
Python dispatch time is outside this measurement. Overlapping time within each
region is counted once. Independent medians may differ slightly after subtraction.

| Timed graph | B1 span, ms | B4 span, ms |
| --- | ---: | ---: |
| Native | 14.05 | 14.69 |
| GQA and GDN decode | 16.11 | 19.91 |
| MLP and attention projections | 12.67 | 14.25 |

A full graph span excludes host scheduling, prefill and sampling. Use the
unprofiled wall-clock results for throughput. The next targets are a GQA reader
that accepts the native KV strides, and a recurrent kernel with support for the
padded vLLM state stride, slot-zero padding and packed inputs.

## Reproduce

Use the two [benchmark environments](README.md#environment-and-installation) and a
CUPTI-enabled image. The native run needs the TileOPs source on PYTHONPATH for
the collector and must have no plugin installed. The other runs load the plugin.
The analyzer checks for the specific graph boundaries used by this revision.

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0
python bench/profile_graph.py "$MODEL" results/native-trace native
# Switch to the candidate environment
python bench/profile_graph.py "$MODEL" results/attn-trace gqa+decode
python bench/profile_graph.py "$MODEL" results/linear-trace gemm+proj
python bench/profile_summary.py results/native-trace results/attn-trace results/linear-trace
```

## Adapter review

* [GQA](tileops_vllm/attention.py#L69-L85) gathers the entire rectangular block table,
  including unused columns. The kernel wrapper then makes K and V contiguous.
  A longer maximum context can increase traffic even on a short request. Clamping an invalid
  live block ID could silently substitute an unrelated page. Validate live entries separately
  from padding in diagnostic runs. See the [single-pass experiment](https://github.com/superAngGao/tileops-vllm/blob/experiment/gqa-pack/PACK.md).
* [GDN decode](tileops_vllm/adapters.py#L222-L263) gathers a 3 MiB state per active sequence per layer,
  then masks and scatters the result. That is a 12 MiB state for B4, before accounting for
  intermediate copies. The logical pool row includes padding. A direct kernel needs the true row stride,
  FP32 state, active slot IDs and a guarantee that slot zero is never written. The current code
  scatters the old value back for padded slots. Avoid re-running convolution on failure.
* [GDN prefill](tileops_vllm/adapters.py#L138-L157) casts FP32 gate tensors to match BF16 queries.
  The [native producer](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/third_party/flash_linear_attention/ops/fused_gdn_prefill_post_conv.py#L216-L220)
  deliberately allocates both gates in FP32. The single changed poem does not isolate casting
  from differences in the reduction. Compare native, native with rounded gates, and TileOPs on
  the same hidden states before enabling this by default.
* [Linear routing](tileops_vllm/adapters.py#L54-L95) uses shape and dtype checks but has no
  measured crossover by token count. The [default](tileops_vllm/runtime.py#L5) enables MLP
  GEMM alone even under eager. Single-request graph gains were measured for GEMM plus
  projections. These configurations should be evaluated separately.
* [Registration](tileops_vllm/__init__.py#L26-L49) and selection depend on process-local state.
  Changing that state after capture cannot change a recorded graph. GQA has separate guards
  and a shared CUSTOM backend slot. Before serving, resolve each engine's policy before capture,
  check backend ownership and verify actual coverage. [Sample comparison](tileops_vllm/runtime.py#L21-L40)
  checks finiteness and records the first sample per key. It currently has no numerical acceptance
  threshold.

For a 4,096-token prompt, run both profiler invocations with `--long` and analyze
with `python bench/profile_summary.py NATIVE_TRACE ATTENTION_TRACE --long`. This adds
the first decode replay at 4,097 cached tokens, with vLLM's own page geometry.
Our exploratory long-prompt run matched all 32 IDs, but another workload appeared
on the same GPU, so its timing is excluded.
