# [Perf][GDN] Use vLLM's convolution history, recurrent state and input views directly during single-token decode

In [vLLM's GDN decode path](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2659-L2704), the convolution updates its history and produces packed QKV. The recurrence consumes QKV and the gates, then updates a separate state pool. Both operations use the same request slots. Each owns a different state update.

## Scope

- [ ] **D02 · CausalConv1dUpdateFwdOp** — Read the input row stride and all three history strides. Update the selected slots in place through `conv_state_indices`. Keep the existing contiguous path. The [current kernels](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/_kernels/mamba/causal_conv1d.py#L736-L914) flatten the channel and history dimensions. Supporting just the slot stride would still leave this view invalid.
- [ ] **D01.1 · GDNFwdOp** — Use the actual FP32 state slot stride with `state_indices`. Keep the pool alias and avoid the [full-pool copy and writeback](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/_ops/linear_attention/_delta_rule.py#L44-L93).
- [ ] **D01.2 · GDNFwdOp** — Read the five token views directly when each row is dense and aligned. Use the actual batch strides of Q, K, V, g and beta in [single-step decode](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/_kernels/linear_attention/gdn/decode.py#L144-L174). Preserve gate semantics.

## Reproduction

Qwen3.8-27B, BF16, TP1, H200, vLLM 0.35.0, TileOPs `97dff3e4d`. Strides below are in elements. Use B=1 and B=4.

| Tensor | Shape | Layout to exercise |
|---|---|---|
| Convolution history | [P, 10240, 3] | (1703936, 1, 10240) |
| Convolution input | [B, 10240] | (16384, 1) |
| Recurrent state | [P, 48, 128, 128] | (851968, 16384, 128, 1) |
| Q, K, V | [B, 1, H, 128], H = 16, 16, 48 | Split a packed row at 2048 and 4096. Test row strides 16384 (native convolution) and 10240 (compact producer). |
| Raw gates | each [B, 1, 48] | Split a [B, 96] projection for a row stride of 96. |

With the native history layout, `conv_state.view(P, -1)` failed on all six sampled inputs. Independent contiguous copies gave matching active history in six of six checks. The convolution output relative L2 difference against vLLM ranged from 0.0021 to 0.0030. The integration still uses native convolution.

In isolated B4 recurrence tests, a compact 8-slot pool took 6.59 µs with compact inputs and 16.32 µs with sliced inputs (QKV row stride 10240). With compact inputs and 128 padded slots it took 667.61 µs. These are medians of summed GPU kernel times over five CUDA Graph replays using CUPTI. They exclude convolution and the rest of the model.

## Acceptance checks

- [ ] Start from native prefill history, then advance several decode steps. Compare convolution output, history, recurrent output and state against compact controls. Verify inactive slots and padding remain untouched. Each active history and state advances exactly once per step.
- [ ] Vary pool capacity at fixed active batch size and alternate layouts at fixed shapes. Check kernel argument pointers and profile copies independently for each op. Cover reordered slots, padding, eager execution and CUDA Graph replay.
- [ ] Retain TileOPs slot 0 as valid and -1 as skipped. Map the framework's reserved slots at the adapter boundary. Decide any whole-layer fallback before the first mutation.

Keep fused prefill, speculative decoding, KDA and the shared output-buffer contract out of this change.
