# Local layout verification

[Boundary review](BOUNDARIES.md) · [57 decisions](layout_status.csv) · [Model measurements](layout_runs.json) · [Microbenchmarks](layout_micro.csv) · [GDN retest](gdn_validation.json) · [Source map](README.md)

TileOPs `1fb8fd579` to `6498a44df`, plugin from `8be4480` with adapters at `160a484`. H200, vLLM 0.35.0,
Qwen3.8-27B BF16 text TP1. All changes are local. The historical patch is
unnecessary on this branch. The default selection is unchanged.

**Decision.** Keep the three GDN routes opt-in. Measure the requested
combination against a clean vLLM engine before enabling it. In particular,
D01 and D02 together did not consistently match native throughput. The
combined token and speed checks below apply to a particular pair of runs.
No other model or distributed execution has been qualified.

## Placement and coverage

The CSV records the current adapter status. All 57 entries remain in the
[release plan](NEXT.md). Only the Qwen text routes are in scope for
model performance validation in this phase. There are four opt-in paths,
five kernel-only candidates, eight unchanged integration
paths, 34 retained native paths and six with no matched op. The categories
describe the inventory. They do not count the additional kernels outside it.

| Scope | Local behavior | Guard or unresolved requirement |
| --- | --- | --- |
| D01 | One-token pooled GDN keeps state and input pitches. Optional contiguous `out` is validated on every mode. Pooled decode writes directly and zeros -1, other modes copy into it. BF16 bias widens on load | The adapter passes `pool[1:]` with rebased slots. vLLM zero and negative padding skip state writes. Never fall back to the whole layer after updating convolution |
| D02 | Update reads the original padded history, supports token stride and rounds products on request. `decode+conv` uses the returned activation. Projection storage stays intact | Only BF16 width 4, no bias, SiLU and channel-contiguous history. Keep native convolution for unsupported layouts. Preserve fused prefill |
| A01 / A02 | Upstream GQA reads physical pages. The caller retains the single cache write | The read adapter cannot change append ordering. No page renumbering |
| C26 | `gate_dtype=torch.float32` keeps transformed gates in packed value-major prefill. Set `offsets_dtype=cu.dtype` to use vLLM offsets directly | Batch state gather and writeback remain with vLLM. No pooling, speculative decoding or forced BF16 gates in this mode |
| KDA, GLA, DeltaNet, SSD | Pitched state and inputs where supported. KDA and SSD update in place. GLA and DeltaNet return a separate final state | Preserve rollback and multi-step behavior. No synthetic slot mapping for a batch-ordered state |
| MHA, MLA, DSA and gather | MHA reads independently pitched K/V rows and heads in regular and WS kernels. MLA writes from independent latent and rope row views. Gather reads page and row pitches and writes pitched destinations | MHA flat rows cannot express arbitrary page gaps. MLA destination format and DSA encoded records remain unchanged. No model evidence for other physical records |
| GatedPoolCompress, BlockIndexPrepare, indexed attention and fused GDN | KV and score rings have independent slot strides, same slot IDs. Retain batch order for the others | A position is not a physical slot. Fused writers cannot safely run a second update. No matching Qwen call |
| Mamba2, SelectiveScan, NGramHash | Keep current contracts. Regressions exercise NGramHash context and rollback | The vLLM selective update can have different source and destination indices. Do not equate it with batched SSD |
| C36–37 | Reuse FP8 keys and scales, accept score row pitch. Check tail, offsets and selected scores on ties | vLLM paged sparse scoring needs its page table, lengths and schedule. Preserve native backend |
| Shared expert, ordinary MoE, Embedding and FP8 BMM | Prepare immutable shared expert slices at load or reload, then use local weights and retain the outer reduction. Read padded embedding rows directly without changing tied weights | No NCCL test. Preserve max_norm writes, routing, token dispatch and reduction. No evidence for a per-step FP8 B repack on this model |
| C25/33, C29 | Direct pitched 2D concat and per-group quantization. `gate_last=True` reads a right-hand gate with no concat | Keep existing in-place quantization and scale layout. No quantized model or right-gate execution in this Qwen run |
| C27, MLA/NSA varlen, C16–21/40, sampling | Retain original paths | No measured encoder, channels-last, broadcast residual or cropped vocabulary pack here. Verify offsets, masks, RNG and rejection rules on matching models first |
| C02–14/22–24/30–32/34–35/38/41–46 | Keep existing activation and norm guards. Preserve fused gated norm, position variants and static sink lifetime | See individual rows for requirements. No replacement based on shape alone |
| L01–08 | No weight rewrite or transposition at runtime | Retain the output-projection findings below |

## GDN retest on the local branches

Use `select("gdn")` for C26. Add `"decode", "conv"` for D01 and D02.
The plugin keeps vLLM's initial-state gather and final scatter. A short
packed call uses one FP32 gate scan, one triangular solve, and one pass
over the chunks. The last pass forms and rounds the two WY products
before applying the state projection. The scan and inverse reuse programs
when the packed length changes with the same batch size, dtype and layout.
An input with a different batch size or pitch can trigger compilation.
Prewarm before serving. The throughput runs exclude first compilation.
One uncached build took about 30 s. With the compiled programs loaded,
changing 102 to 114 and 473 tokens took under 2 ms for the first new call
in the final sample replay. These are synchronized operator timings.

### Isolated GPU measurements

H200, 41 warmed graph replays per input. Times are median GPU busy µs.
The vLLM reference used its Triton implementation with chunk metadata
prepared before timing. The measured TileOPs call includes dispatch to
three kernels, with no offset cast. GPU timings exclude Python execution.
The first two rows cover eight recorded layer inputs from two batches.
The next row uses two layers from a batch of lengths 65, 128, 129 and 151.
The last three use random nonzero initial states and int64 offsets.

| Packed tokens | vLLM (7 launches) | Local (3 launches) | Max relative L2 output / state |
| --- | ---: | ---: | ---: |
| 102 | 49.54–50.11 | 48.38–48.61 | Both bitwise equal |
| 114 | 50.08–50.40 | 48.42–48.83 | Both bitwise equal |
| 473 | 95.97–96.19 | 84.29–87.26 | 2.44e-5 / 1.52e-5 |
| 128 | 43.42 | 42.43 | 7.72e-6 / below 5e-9 |
| 512 | 84.86 | 80.99 | 2.04e-5 / 1.38e-5 |
| 1024 | 142.21 | 128.45 | 4.03e-5 / 1.53e-5 |

A common scaling helper slowed the existing BF16 path in an intermediate
build. The final kernel keeps the original BF16 arithmetic separate.
Repeated in stock, local, local, stock order on one GPU, medians of the
two 41-replay medians for B1, B2 and B4 at 128 tokens per sequence were
21.072 → 21.056, 26.625 → 26.608 and 44.928 → 44.768 µs. The small
differences are within run-to-run variation. The public default is unchanged.

### End-to-end checks

The initial WY revision passed all chats with prefill alone but failed
the sixth chat when combined with decode. Matching FP32 scan order, applying
decay before the step size and delaying the identity addition in the solve
removed that counterexample on these prompts. The checks include 96 calls
to packed prefill with FP32 gates and int32 offsets, with the first output
and final state sampled. Test the combination actually being deployed.

For `s7v`, standalone C26 and the three-stage combination each matched
8/8 greedy chats and all 5 fixed sequences, both eager and with decode
graphs. Across 126 paired chat tokens the maximum absolute log probability
difference was 0 for C26 alone and 0.09208 with decode. The C26 first
sample matched on both output and final state. Both graph runs were
rejected by the no-slowdown check. Eager was used for coverage and
correctness only. Earlier numerical candidates remain in the JSON,
including the single-stage passes that failed in combination.

| Separate processes, 11 repeats | B1 native → local tokens/s | B4 native → local tokens/s | Strict |
| --- | ---: | ---: | --- |
| C26 | 61.64 → 59.69 | 243.63 → 242.21 | Fail |
| C26 + D01 + D02 | 61.64 → 60.29 | 243.63 → 244.48 | Fail |
| Installed wheel, A01 + C26 + D01 + D02 | 64.09 → 64.30 | 245.95 → 245.36 | Fail |

The last pair was a separate test on a different GPU. The exact local
wheel passed all 8 chats and 5 fixed outputs with the four groups enabled.
Its largest absolute log probability change was 0.09996. B1–4 graph
captures showed 16, 16, 32, 32 physical GQA reads. Each matched the GQA
call count. The decode, pooled state, direct output and convolution
counts also matched one another. The B4 throughput difference was
−0.24%. No tolerance was applied in the strict result.

The graph measurements include prefill and host work. The B1 native
samples spanned 511–802 ms. The combined B1 latency changed from
around 531 to 499 ms within one run. The server used isolated containers,
but device occupancy changed during the measurement window. Retain the
raw samples and avoid treating these results as a stable throughput gain.

### Same-engine crossover

To separate graph selection from process restarts, capture three graph
sets once and alternate requests on the same engine. Compare against
`off`, which leaves the OOT classes registered. Use two warmup rounds and
all six orders twice at each batch size. Check every request's 31 graph
replays and all token IDs, including a separate native control. Each row
below is a median of 12 full requests in ms, lower is better. The capture
order was reversed in the second run of each pair. The two prefill runs in the table
use the final kernel. Earlier three-stage results in ab3 and ab4 are
diagnostics from before the last numerical fix.

| Run | Batch | Off | D01 | D01 + D02 | C26 + D01 + D02 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ab1 | 1 | 503.85 | 505.11 | 500.12 | — |
| ab1 | 4 | 520.89 | 524.90 | 520.25 | — |
| ab2 | 1 | 508.78 | 511.62 | 507.30 | — |
| ab2 | 4 | 529.95 | 532.35 | 527.66 | — |
| ab5 | 1 | 504.30 | — | 501.66 | 495.68 |
| ab5 | 4 | 542.84 | — | 525.57 | 522.52 |
| ab6 | 1 | 499.85 | — | 497.84 | 494.32 |
| ab6 | 4 | 512.86 | — | 511.53 | 511.52 |

In ab5 and ab6 the combined path was faster than off in 48/48 paired
rounds. In ab5 B4, time before the first replay was unusually high for
off (68.58 ms vs 48.83 ms with all three stages). In ab6 B4 it was
49.36 vs 46.41 ms. These spans also include scheduling and sampling.
A further crossover (ab7) used prefill alone for the middle configuration.
Its B1 medians for off, C26 alone and all three stages were 499.51,
490.72 and 491.68 ms. At B4 they were 521.39, 515.44 and 517.83 ms.
These paired experiments help explain the separate runs. They do not
override a failed comparison with a clean native control.

## Earlier model validation

The native process had no plugin installed. Each capture used a fresh engine
with prefix caching off, 128 blocks and FULL_DECODE_ONLY at sizes 1–4.
Eight greedy chats used up to 96 new tokens. Fixed prompts used 128 input
tokens and 32 output tokens. Throughput includes prefill and host overhead.
Each measured request replayed 31 decode graphs. Rates are medians after
two warmups. Raw per-request seconds and per-graph microseconds are in
[layout_runs.json](layout_runs.json).

| Run | Repeats | B1 native → local tokens/s | B4 native → local tokens/s | Chats | Fixed sequences |
| --- | ---: | ---: | ---: | ---: | ---: |
| D01+D02 | 11 | 63.69 → 63.07 | 244.89 → 242.12 | 8/8 | 5/5 |
| Installed wheel, D01+D02 | 15 | 62.72 → 62.89 | 244.90 → 241.60 | 8/8 | 5/5 |
| Installed wheel, A01+D01+D02 | 9 vs 15 | 62.72 → 62.98 | 244.90 → 240.97 | 8/8 | 5/5 |

The D01-only native control in `real4` had unusually long and variable
latencies. It is preserved in the data and excluded from speed claims.

In eager comparison mode each of D01 and D02 ran 2,880 times. Only the first
batch was sampled for numerical error. Convolution outputs and history matched
exactly. Relative L2 errors were 6.99e-11 for recurrence output and 4.97e-8 for
state. At capture, convolution, pooled recurrence and direct output counts
were 48, 48, 96 and 96 for B1–4, respectively. The combined GQA run also
recorded 16, 16, 32 and 32 physical page reads. Capture counts include
repeated capture work. They are not calls per generated token.

### Where time went

CUPTI traced five warmed graph replays per batch with no dropped records.
Times below are medians in µs. Kernel columns sum the 48 occurrences in
each replay before taking the median. Graph span is elapsed GPU time from
the earliest start to the latest end, including other kernels and overlap.

| Batch | Native conv → local | Native recurrence → local | Native graph → local |
| --- | ---: | ---: | ---: |
| 1 | 135.2 → 101.8 | 181.9 → 168.0 | 14489.6 → 14485.9 |
| 4 | 139.9 → 122.1 | 384.4 → 371.1 | 15084.4 → 15088.7 |

The original direct-output experiment still had 144 extra nodes for
conversion of slots and bias. Slots are now computed once per index tensor,
size and stream in a single forward context. A new forward rebuilds them
even if the scheduler reuses the same allocation. During replay the graph
reads the current slots. Bias is read directly from the live parameter.
This leaves six extra nodes per graph. The state pool does not require an
active-slot gather or full copy. Additional peak PyTorch allocation was zero
bytes in the warmed isolated supplied-output tests, excluding the preallocated
inputs, outputs and weights. This is not a process-wide memory measurement.

### Earlier C26 counterexample

Both eager and graph comparisons hit FP32 gates 96 times. The first sampled
output and final-state relative L2 errors were 0.00339 and 0.00362. The sixth
chat, a poem continuation, diverged at generated token 5 in both modes.
Both fixed batches matched. Keeping FP32 gates alone did not resolve the
model mismatch. The packed prefill regression checks uneven segments against
an independent recurrence, preserves the initial state and rejects unsupported
modes. This was the original full-precision gate experiment, before changing
the triangular solve and the order of the products. See the retest above.

## Old and new adapters

One additional same-GPU sweep ran the original plugin on stock TileOPs,
native vLLM, the new D01 adapter and finally D01+D02 in separate processes.
Each used 11 repetitions per batch. The old plugin staged active state rows.
Only D01 was selected for the first and third processes.

| Batch | Original D01 | Native | New D01 | D01+D02 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 54.48 | 62.97 | 63.59 | 58.54 |
| 4 | 204.84 | 242.39 | 245.62 | 241.83 |

D01 matched all chats and fixed sequences. This sweep improved over the old
adapter by 16.72% and 19.91%. The margin over native was 0.98% and 1.33%.
Given variation across runs, this is not evidence for a stable advantage over
native vLLM. D01+D02 remained opt-in, including at B1 where the final sweep
was slower than the earlier measurements.

## Additional measurements

CUPTI medians in µs, 41 warmed graph replays. These isolated inputs exercise
kernel capabilities. None of the synthetic cases establishes model coverage.

| Case | Reference | Local | Notes |
| --- | ---: | ---: | --- |
| D01 packed decode with supplied output and BF16 bias, B4 | 6.496 | 6.592 | New options, separate runs. Padded 64-slot B4 took 6.528 |
| D02 pitched B1 with BF16 products | 1.793 | 1.408 | vLLM reference. Live outputs and state identical for B1–4 |
| D02 pitched B4 with BF16 products | 2.080 | 1.760 | Keep default FP32 multiplication for original callers |
| C26 128, 256, 512 packed tokens | 21.151 / 26.592 / 44.928 | 21.120 / 26.431 / 44.864 | Original BF16 gates. Earlier FP32 candidate before the WY correction took 21.088 / 26.593 / 45.056 |
| MLA write 2048 × 576 with both inputs split | 8.416 | 2.016 | 3 launches to 1. Packed 2.016 to 2.016. Skip and both cache precisions tested |
| MHA WS D64 two queries | 6.976 | 7.008 | Repeated packed call 6.976. D128 unchanged |
| GLA / DeltaNet single token, padded state and split inputs | 14.304 / 12.992 | 2.592 / 2.336 | Initial state unchanged, separate last state |
| Sparse FP8 scoring 1 group, pitched keys and scales | 9.920 | 4.768 | Separate runs. 2 groups 24.385 to 20.608 |
| Top-k, 32768 scores with gap 64 | 123.873 | 122.016 | Valid selection and scores on ties. No promise of identical order |
| Shared expert TP2 rank 0 / rank 1 | 38.974 / 39.328 | 31.490 / 31.552 | Simulated ranks, 11 to 9 kernels. No collective timing |
| Concat / FP8 quant 4096 × 1024, row gap 64 | 17.281 / 11.936 | 6.112 / 2.816 | Independent ops. Split at 320 crosses a group of 128 |
| Right-gate SwiGLU 4 × 34816 | 3.712 | 1.152 | Explicit half exchange versus one direct kernel |
| Right-gate SwiGLU 2048 × 34816 | 224.383 | 49.984 | Default left gate 49.888 to 50.656 in one sweep. No default code path switch |

The microbenchmark CSV preserves the order and input arguments from the
local lab scripts. Stock rows use the TileOPs base. Local rows use the
corresponding stage of development. Cases in a log may repeat to check
cache reuse. For C29 the right-gate reference includes the cost of swapping
the two halves. Repeating the 2048-row default left gate in stock, local,
local, stock order gave 50.015, 49.856, 50.879 and 50.112 µs. This small
variation prevents a claim of zero measured change for every shape.

## Repeated default and layout checks

[Repeated measurements](layout_recheck.csv) include 52 paired cases from
nine scripts. The H200 ran stock, local, local, stock in separate
processes. Each timing uses 81 warmed CUDA graph replays and the same
input generator. When a case repeats in a process, first take the
within-process median. The file keeps both process medians per build.
The default-path comparison spans convolution, GLA, DeltaNet, MHA WS,
top-k, shared experts, embedding, concat, FP8 quantization, MLA writes
and SwiGLU. It also contains sliced inputs and the explicit half-exchange
control for SwiGLU. The different GPU and run order explain why these
numbers should be compared within each file.

The packed MHA D64 and packed GLA with an initial state were unchanged.
The default 2048-row left gate measured 49.87 → 49.33 µs. Some
unmodified layouts had small positive deltas, including B1 convolution
(+0.0315 µs), FP8 group quantization (+0.01575 µs) and the full TP2
shared-expert path (+0.22 and +0.50 µs). The last comparison simulates
two ranks. It excludes communication. Check the individual samples
before attributing a small change to the implementation.

The [101-replay follow-up](layout_followup.csv) covers 14 of those cases.
Both B1 convolution controls and packed B4 had identical medians. The
packed convolution emitted byte-identical CUDA source. The B4 split view
went from 3.424 to 1.440 µs. Differences on the two FP8 quantization
cases were +0.00025 and −0.0155 µs. The left gate changed by +0.0005
and −0.24 µs. The explicit exchange control increased by 0.096 µs at
2048 rows. The two full-weight MoE cases increased by 0.944 and
1.3275 µs on this intermediate build (`9d887e346`).

### Shared expert control

For the final revision the load-time sharding helper is additive.
The complete full-weight forward method matches stock source exactly.
The two revisions after the Qwen runs at `3a4d095bf` affect only this
shared-expert operator, which the tested checkpoint does not call.

[Shared-expert measurements](moe_recheck.csv) use two simulated ranks
without communication. The first run (`moecheck`) timed the full-weight
control before testing load-time preparation. The full-weight path rose
from 34.37 to 35.20 µs on rank 0 and 34.19 to 35.20 on rank 1. All four
processes verified that the forward source was identical. Preparing the
shards once reduced the call from 11 launches to 9 and took 29.06 and
29.20 µs. Both outputs matched exactly. Four focused tests passed on
the final revision, including the weight reload case.

The per-kernel trace (`moeparts`) did not reproduce the increase.
The full-weight controls measured 34.3995 → 34.384 µs and
34.160 → 34.1605 µs. Both builds ran the same 11 kernels. On rank 0,
the two weight preparation kernels took about 3.07 and 4.13 µs.

A final control (`moebalance`) used one import path, verified the loaded
build and the unchanged forward source in every process, then compared
stock/local/local/stock and the reverse order. Each process used three
sets of 101 replays per rank. Both builds produced both timing ranges,
around 34.3 and 35.5 µs. Medians across the four processes per build were
34.896 → 34.896 µs and 34.9285 → 34.9115 µs. The earlier increase was
not reproducible under this control. Its cause is unresolved.

## Reproduction and limits

Use the local TileOPs checkout on PYTHONPATH. In the plugin worktree,
run the native reference in a clean environment before installing this package.
Use a new process for each graph selection. `MODEL` points at the local weights.

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0
python bench/run.py "$MODEL" results/native native --graph --repeat 11
python -m pip install --no-deps .
python bench/run.py "$MODEL" results/decode decode --graph --repeat 11
python bench/run.py "$MODEL" results/both decode+conv --graph --repeat 11
python bench/run.py "$MODEL" results/check decode+conv gdn gdn+decode+conv --repeat 1
python bench/run.py "$MODEL" results/prefill gdn --graph --repeat 11
python bench/run.py "$MODEL" results/gdn gdn+decode+conv --graph --repeat 11
python -m bench.crossover "$MODEL" results/cross.json --prefill --reverse
python -m bench.crossover "$MODEL" results/isolated.json --prefill-only
python -m bench.paired results/native/native.json results/gdn/gdn+decode+conv.json --strict
python bench/run.py "$MODEL" results/all gqa+gdn+decode+conv --graph --gqa --repeat 11
python -m bench.paired results/native/native.json results/all/gqa+gdn+decode+conv.json --strict
python -m bench.paired results/native/native.json results/both/decode+conv.json --strict
```

The strict check exits nonzero for a token mismatch or any slower median.
It also rejects missing graph captures. The eager comparison samples only
the first batch and counts subsequent calls. The local lab retains the
per-case scripts, raw timings, captured node records and generated IDs. The diagnostic
`bench.crossover` runs in its own process. Its `off` case keeps the plugin
installed. The plugin never imports this benchmark or patches graph
management in normal use.

The tested adapter wheel has SHA-256
`17bb64eef56928d65798c9bc103b44b203b3dd9e863d03fe205e34de969d921f`.
Install the corresponding local TileOPs separately.
The installed package passed 22 tests and 13 subtests in the vLLM
environment. The positive D01 pair passed strict validation. The slower
D01+D02 wheel pair correctly failed it. Pre-commit passed on the 73
changed TileOPs files. The manifest, op base and compile-key suite passed
611 tests with two skips. A broader GDN run had 86 passes, 22 skips
and one failure. The external builder test still expected the old manifest
parameters. It now checks the three new parameters and output buffer reuse.
The final focused run passed all 11 selected cases including that test,
buffer alias rejection, bias conversion, irregular segments, grouped heads,
empty sequences, length changes and a staged CPU triangular solve.
The full GDN suite has not been rerun on the final revision.

GPU regression batches overlap and must not be added. The final layout
selection passed 90 cases. Separate runs passed 34 MLA write cases, 28
SwiGLU cases, 41 gather and recurrent checks, 16 MHA cases, 30 embedding
cases and the other focused cases noted below. Full-model tests were limited
to this checkpoint, short prompts and TP1. No throughput guarantee applies
to untested layouts, architectures, quantized models or other workloads.

## D01 isolated recurrence

H200, CUDA graph, 41 CUPTI replays per row. Median GPU busy time in µs including
copies, same GPU and seeds. Compare with a **direct pooled call** on base TileOPs.
This is separate from the plugin's historical active-slot gather. Each case compared
valid outputs, the returned state pointer and all backing storage including gaps
against the packed call before timing. B4 slots [3,1,-1,0] test TileOPs semantics.
The plugin separately reserves 0 for vLLM.

| B | Pool slots | Padding in FP32 elements | Inputs | Base | Local |
|---|---|---|---|---:|---:|
| 4 | 8 | 0 | packed | 6.496 | 6.496 |
| 4 | 8 | 0 | split | 16.448 | 6.528 |
| 4 | 8 | 65536 | split | 63.199 | 6.432 |
| 4 | 64 | 65536 | split | 353.500 | 6.432 |
| 1 | 8 | 65536 | split | 45.375 | 2.913 |
| 4 | 8 | 128 | split | 63.104 | 6.464 |

## Prior output projection experiment

Keep the separate local report in `qwen38-27b-output-projections/README.md`.
For the stacked baseline with Gate/Up, Down, QKVZ and BA, adding L04 and L06
improved B1 by 0.83–1.44%. Adding L04 hurt B4 by 1.34–1.37% even with a faster
kernel. L06 alone was near neutral at B4. These measurements do not justify a
blanket switch. L07/L08 were outside that comparison.

## Additional operator evidence

Same-device CUPTI graph medians, µs. Synthetic layouts do not establish that
the model uses the operator. A dash means the baseline cannot consume the view.

| Case | Base | Local | Check |
| --- | ---: | ---: | --- |
| KDA B4 8 slots packed | 7.008 | 7.008 | Packed reference and storage identity |
| KDA B4 64 padded slots, five slices | 355.869 | 6.944 | One kernel, sentinel and gap checks |
| D02 B4 dense history, x stride 16384 | 3.839 | 1.600 | One kernel, same packed result |
| D02 B4 history (1703936,1,10240) | — | 1.760 | vLLM 2.080, live history identical, outputs differ up to 0.0625 BF16 on random data |
| D02 B1 history (1703936,1,10240) | — | 1.504 | vLLM 1.823, default FP32 products, prior to rounding option |
| Embedding 8192 × 5120, 6 IDs, gap 64 | 115.455 | 1.537 | Read-only table unmodified, 30 tests passed |
| Gather BF16 width 576, destination gap 64 | 4.608 | 2.080 | 24 tests passed incl. strided columns fallback |
| Gather FP8 width 576, destination gap 64 | 4.930 | 2.336 | Independent scale, 2.400 with pitched pages and rows |
| MHA D80 two queries packed | 14.624 | 14.624 | Independent K/V pitches 14.592 |
| MHA D128 one query packed | 8.288 | 8.256 | Independently pitched rows 8.448 |
| GatedPoolCompress 4 requests, one token | 1.568 | 1.568 | Different pitches for KV and scores |
| SSD 4 batches packed | 3.680 | 3.680 | 3.841 with 32 elements of batch padding |

The D02 API returns a fresh output. vLLM's native update can overwrite the input.
The pooled recurrent tests include negative slots, but vLLM 0.35's GPU convolution
skips the null block 0. Passing -1 directly to native convolution was invalid in the
initial synthetic comparison. Each backend now receives its own sentinel.
For D02, 21 selected tests passed including two expanded recurrent checks.
The first broader GDN/KDA run had 33 passes and 4 skips.
