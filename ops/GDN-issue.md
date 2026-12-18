# [Perf][vLLM] Use native cache layouts and input views in paged GQA and GDN decode

vLLM gives TileOPs views into shared GPU allocations. The logical shapes match, but strides can differ from a compact tensor. Repacking these views can cost more than the operator itself. For writable state, updating a temporary copy also risks losing the update.

The goal is to use the original storage, physical page IDs and state slots directly for supported layouts, while keeping existing contiguous paths and safe fallbacks.

## Implementation plan

- [x] **Paged GQA — read KV pages directly** (merged in #3417). `GQAPagedFwdOp` accepts strided 4D K/V views and uses the original physical page IDs. This removes the adapter's page gather and page-table rebuild for supported layouts. vLLM still owns cache writes.
- [ ] **GDN decode — update the recurrent state in place.** Pass the actual slot stride to the single-step kernel in `GDNFwdOp`. Use `state_indices` to update only active slots and preserve the original pool alias. Verify that increasing pool capacity at fixed batch size no longer triggers a [full-pool copy and writeback](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/_ops/linear_attention/_delta_rule.py#L44-L93).
- [ ] **GDN decode — read Q, K, V and both gates directly.** Use each input's batch stride when its rows are dense and aligned. Keep the existing gate semantics. With a compact state pool, verify that the [five input copies](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/_kernels/linear_attention/gdn/decode.py#L144-L174) disappear.
- [ ] **Causal convolution — advance the original history once per step.** In `CausalConv1dUpdateFwdOp`, read the input row stride and the history's slot, channel and time strides. The [current kernels](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/_kernels/mamba/causal_conv1d.py#L736-L914) flatten channel and time, which fails even if the slot stride is known. Reuse the history left by native fused prefill and update only `conv_state_indices`.

## Evidence from Qwen3.8-27B

BF16, TP1, H200, vLLM 0.35.0. The baseline is TileOPs `97dff3e4d`. Strides are in elements.

| Case | Layout and observed behavior |
|---|---|
| [Paged GQA](https://github.com/tile-ai/TileOPs/pull/3417#issuecomment-7835738045) | K and V share pages. Each view has shape `[P,832,4,256]` and strides `(1703936,2048,512,1)`. At batch 4, [isolated decode](https://github.com/tile-ai/TileOPs/pull/3417#issuecomment-7836396987) fell from 109.68 µs with the gather workaround to 12.88 µs with direct reads. |
| Recurrent state | FP32 `[P,48,128,128]` has slot stride 851968 for 786432 elements per slot. At batch 4 with compact inputs, 8 compact slots took 6.59 µs, 8 padded slots took 47.62 µs and 128 padded slots took 667.61 µs. |
| GDN inputs | QKV row stride is 16384 after native convolution or 10240 for compact packed QKV. A split gate projection has row stride 96. With 8 compact slots, switching from compact inputs to sliced inputs with QKV stride 10240 increased time from 6.59 to 16.32 µs. |
| Convolution | Input row stride is 16384. History `[P,10240,3]` has strides `(1703936,1,10240)`. Flattening failed on all six sampled views. With independent compact copies, active history matched vLLM in all six cases. Output relative L2 difference was 0.0021–0.0030. |

GDN timings are medians of summed CUPTI kernel times over five isolated CUDA Graph replays. They exclude convolution and the rest of the model. The GQA benchmark uses its own protocol. No end-to-end speedup is implied.

## Integration checks

Start with native prefill and run several [decode steps](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2659-L2704). Compare outputs and both state pools against compact controls at batch 1 and 4. Check reordered slots, padding, alternating layouts at fixed shapes, eager execution and CUDA Graph replay. Trace pointers and copy kernels. Each active state must advance exactly once. Inactive slots and padding must remain unchanged.

The adapter should translate vLLM's reserved slots, preserve zero outputs for padded rows and decide whole-layer fallback before convolution mutates history. TileOPs slot 0 remains valid and -1 means skip.

<details>
<summary>Related findings outside the four layout changes</summary>

- The adapter can prepare FP32 `dt_bias` after loading and refresh it on reload. `A_log` was already FP32 in all 48 GDN layers.
- A shared `out` contract needs separate review across prefill and decode.
- [Fused prefill](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/ops/gdn_prefill_conv.py#L79-L109) emits FP32 gates alongside BF16 QKV. Rounding only the gates in vLLM preserved all eight short greedy prefixes. Replacing just the per-layer prefill output reproduced one divergence. Check accuracy against a higher-precision reference separately.
- Keep the existing speculative decode and KDA paths unchanged.

</details>
