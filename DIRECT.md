# Direct paged GQA on Qwen3.8-27B

The unmodified `GQAPagedFwdOp` accepted vLLM's block table and K/V views.
The resulting adapter was slower than the staged adapter at 128 pages.
Keep this as an opt-in experiment. The wheel default remains `gemm`.

[Adapter](tileops_vllm/attention.py) · [Measured data](bench/direct.json) · [Original adapter](https://github.com/superAngGao/tileops-vllm/blob/e723db1/tileops_vllm/attention.py)

## What changed

```python
k, v = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
y = reader(self.scale)(
    query[:n].contiguous(), k, v, m.block_table, m.seq_lens, m.query_start_loc
)
output[:n].copy_(y)
```

The adapter keeps native cache writes. No page-ID clamp, index selection or local
table creation remains. TileOPs at [a90052913](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/attention/gqa/paged.py#L226-L238)
calls `.contiguous()` on both cache views before dispatch. The views share the native
allocation and have strides `(1703936,2048,512,1)`. Their last dimension is 256,
so the head stride of 512 leaves a gap. Packing both views materializes
`128 × 832 × 4 × 512 × 2` bytes per attention layer, or 416 MiB of packed data.
This is the tensor size, excluding reads and any other memory traffic.

## Same-device comparison

One H200, BF16, TP1, vLLM 0.35.0. Each row used a fresh engine in the order
shown. Rates are aggregate generated tokens/s over the entire request.
There were two warmups and seven timed trials per batch. Each request used
128 prompt tokens and 32 greedy outputs. All timed requests had 31 verified
full decode graph replays. Timing excludes chat validation, startup, capture
and subsequent profiling. Only the GQA group was enabled in plugin runs.

| Run | Pages | B1 | B4 |
|---|---:|---:|---:|
| Native FA3, first | 128 | 62.92 | 241.80 |
| Direct | 128 | 40.41 | 156.15 |
| Staged | 128 | 59.22 | 204.55 |
| Native FA3, repeat | 128 | 58.42 | 241.75 |
| Direct, reduced pool | 32 | 54.68 | 210.96 |

At 128 pages direct throughput fell 31.8% at B1 and 23.7% at B4 relative to
the staged adapter. Native B1 shifted by 7.2% between runs. B4 was stable.
The JSON uses the initial native reference for ratios.

Both direct runs and the staged run matched all 126 generated chat tokens
across eight prompts and all 160 fixed-length tokens across five requests
against the first native run. Outputs were stable across repeated requests.
The maximum absolute log-probability difference for matching chat tokens
was 0.1052. The first prefill layer sample had relative L2 error 4.62e-6
against native. Token equality on this sample does not imply bitwise equality.

## CUPTI per-layer decode time

Each value is a median of five replay means across 16 layers in microseconds.
The region begins after the native KV write and ends before output gating.
Columns are independent medians, so they may not sum exactly. The trace
checks recorded zero dropped events. The native trace is from the repeat run.

| Path | Batch | Gather | K/V copies | Attention | Entire read |
|---|---:|---:|---:|---:|---:|
| Native | 1 | — | — | 12.41 | 12.41 |
| Staged | 1 | 35.52 | 15.13 | 7.29 | 61.53 |
| Direct | 1 | — | 579.90 | 7.78 | 588.87 |
| Native | 4 | — | — | 12.96 | 12.96 |
| Staged | 4 | 126.29 | 49.63 | 13.78 | 193.38 |
| Direct | 4 | — | 579.89 | 13.93 | 595.07 |

Reducing only the direct run's physical pool override from 128 to 32 pages
reduced the packed size from 416 to 104 MiB. The two copies fell to 147.90 µs
at B1 and 147.77 µs at B4. Core time remained at 7.72 and 13.96 µs.
At B4 the measured 432.13 µs reduction in copies per layer predicts about
214 ms less GPU work across 16 layers and 31 replays. The median wall time
fell from 819.73 to 606.76 ms. This control changes capacity. It cannot
establish a speedup at the same cache budget.

## Reproduce

Follow the [environment instructions](README.md#environment-and-installation).
Use an unpatched TileOPs checkout. To time the old code with this branch's
instrumentation, use a detached worktree with the original plugin files.

```bash
git worktree add --detach ../gqa-staged HEAD
git -C ../gqa-staged restore --source=e723db1 -- tileops_vllm
bash bench/container.sh results/start native --graph --repeat 7
bash bench/container.sh results/direct gqa --gqa --graph --repeat 7 --cupti
bash ../gqa-staged/bench/container.sh "$PWD/results/old" gqa --gqa --graph --repeat 7 --cupti
bash bench/container.sh results/native native --graph --repeat 7 --cupti
bash bench/container.sh results/small gqa --gqa --graph --repeat 7 --cupti --blocks 32
python -m bench.direct_summary results/native results/old results/direct \
    --start results/start --small results/small
```

The CI image uses a pinned vLLM wheel overlay with `--no-deps`. The installed
dependencies differ from vLLM's declared pins. The test covers short offline
requests only. Pool capacity and production concurrency need separate validation.
