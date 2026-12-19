# Local layout verification

[Boundary review](BOUNDARIES.md) · [57 decisions](layout_status.csv) · [Model measurements](layout_runs.json) · [Microbenchmarks](layout_micro.csv) · [Source map](README.md)

TileOPs `1fb8fd579` to `217db9fdf`, plugin from `8be4480` with adapters at `547f62d`. H200, vLLM 0.35.0,
Qwen3.8-27B BF16 text TP1. All changes are local. The historical patch is
unnecessary on this branch. The default selection is unchanged.

**Decision.** Keep D01 and D02 opt-in. The combined path matched the model
outputs below. Its end-to-end throughput did not consistently match native
vLLM. C26 is restricted to the comparison harness after a greedy token mismatch.
No other model or distributed execution has been qualified.

## Placement and coverage

The CSV maps each operator ID to one decision. There are three opt-in paths,
one blocked path, five kernel-only candidates, eight unchanged integration
paths, 34 retained native paths and six with no matched op. The categories
describe the inventory. They do not count the additional kernels outside it.

| Scope | Local behavior | Guard or unresolved requirement |
| --- | --- | --- |
| D01 | One-token pooled GDN keeps state and input pitches. Optional contiguous `out` is validated on every mode. Pooled decode writes directly and zeros -1, other modes copy into it. BF16 bias widens on load | The adapter passes `pool[1:]` with rebased slots. vLLM zero and negative padding skip state writes. Never fall back to the whole layer after updating convolution |
| D02 | Update reads the original padded history, supports token stride and rounds products on request. `decode+conv` uses the returned activation. Projection storage stays intact | Only BF16 width 4, no bias, SiLU and channel-contiguous history. Keep native convolution for unsupported layouts. Preserve fused prefill |
| A01 / A02 | Upstream GQA reads physical pages. The caller retains the single cache write | The read adapter cannot change append ordering. No page renumbering |
| C26 | `gate_dtype=torch.float32` selects post-transform gates in packed value-major prefill with device offsets | Batch state gather and writeback remain with vLLM. No pooling, speculative decoding or forced BF16 gates in this mode |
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

## Model validation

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

### C26 counterexample

Both eager and graph comparisons hit FP32 gates 96 times. The first sampled
output and final-state relative L2 errors were 0.00339 and 0.00362. The sixth
chat, a poem continuation, diverged at generated token 5 in both modes.
Both fixed batches matched. Keeping FP32 gates alone did not resolve the
model mismatch. The packed prefill regression checks uneven segments against
an independent recurrence, preserves the initial state and rejects unsupported
modes. More work is needed to match intermediate arithmetic with vLLM.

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
| C26 128, 256, 512 packed tokens | 21.151 / 26.592 / 44.928 | 21.120 / 26.431 / 44.864 | Original BF16 gates. FP32 took 21.088 / 26.593 / 45.056 |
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
python bench/run.py "$MODEL" results/check decode+conv gdn --repeat 1
python bench/run.py "$MODEL" results/all gqa+decode+conv --graph --gqa --repeat 11
python -m bench.paired results/native/native.json results/both/decode+conv.json --strict
```

The strict check exits nonzero for a token mismatch or any slower median.
It also rejects missing graph captures. The eager comparison samples only
the first batch and counts subsequent calls. The local lab retains the
per-case scripts, raw timings, captured node records and generated IDs.
`bench/run.py` explicitly enables the diagnostic C26 route when given
`gdn`. Normal selection leaves prefill native.

The installed package passed 20 tests and two subtests in the vLLM
environment. The positive D01 pair passed strict validation. The slower
D01+D02 wheel pair correctly failed it. Pre-commit passed on the 72
changed TileOPs files. The manifest, op base and compile-key suite passed
611 tests with two skips. The final GDN rerun passed eight checks for
buffer reuse, alias rejection, bias conversion and packed gates.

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
