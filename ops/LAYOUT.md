# Qwen3.8-27B 接入层的内存布局排查

[算子清单](README.md) · [原始适配器](https://github.com/superAngGao/tileops-vllm/blob/e723db1/tileops_vllm/adapters.py) · [逐次回放数据](../bench/layout_audit.json) · [GQA 直传对照](https://github.com/superAngGao/tileops-vllm/blob/5ec03b1/DIRECT.md)

检查对象是七个接入组、相邻的原生算子和容易搬运整池数据的候选项。H200 数字来自原版 TileOPs `a90052913` 的历史 trace。与上游 [97dff3e4](https://github.com/tile-ai/TileOPs/commit/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767) 比对后，下文引用的实现及规格没有变化。没有把实验补丁的效果计入原版数据。

[GDN 逐项复核清单](GDN.md)

## D01 最值得先处理

[vLLM 的原生 decode](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2659-L2703) 直接把卷积后的 packed QKV、a、b、状态池、槽号和输出缓冲交给一次递推调用。TileOPs 已有 `state_indices`，但[共享 Op](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/linear_attention/_delta_rule.py#L44-L92) 对非连续 `initial_state` 做连续化，若返回的池与原池不同，还会整池写回。每槽数据为 48 × 128 × 128 个 FP32 元素，即 3 MiB。实测槽距 851,968 个元素，紧密存放只需 786,432 个。传入 P 个带填充的槽时，临时副本为 3P MiB，回写也覆盖 P 个槽。此处按源码推导，未拿整池直传的成本代替实测。

旧适配器用 `index_select` 只提取活跃槽，计算后做掩码和 scatter。B4 每层每次提取 12 MiB 状态。[GDN Op](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/linear_attention/gdn.py#L53) 允许带步长的 token，然而 [decode 内核入口](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_kernels/linear_attention/gdn/decode.py#L159-L174) 仍把 q、k、v、g、beta 全部连续化。B1 的单行视图可以满足连续条件，B4 的多行切片带有间隔。

| 每层每次 decode 的 GPU 忙碌时间，µs | B1 | B4 |
|---|---:|---:|
| 活跃槽 index_select | 5.35 | 14.23 |
| 状态 where | 3.85 | 10.78 |
| 状态 scatter | 2.16 | 5.53 |
| 上述三项合并 | 11.36 | 30.50 |
| 5 个 token 视图打包 | 0 | 9.40 |
| 带类型转换的复制 | 1.47 | 1.48 |
| 填充判断和输出掩码 | 4.52 | 5.27 |
| 最后一次输出复制 | 0.95 | 1.06 |
| 上述两项合并 | 5.47 | 6.34 |
| TileOPs 核心递推 | 2.71 | 5.63 |
| 旧适配器完整路径 | 21.03 | 53.37 |
| vLLM 原生完整递推 | 3.33 | 7.58 |

区间从卷积结束到门控归一化开始。每次回放先对 48 层取均值，再对第 5、12、19、26、31 次回放取中位数。各项独立取中位数。旧适配器在 B1 和 B4 每层分别有 9 和 14 个 GPU 节点。五个同名拷贝及单次类型转换按执行顺序、源码和输入布局归因，trace 没有记录 Python 参数名。原生数据见[原报告](../PROFILE.md)。这不是改掉各项后的端到端收益预测。

本分支的[可选补丁](../patches/tileops.patch)已尝试按槽距原地更新。仍需分别验证 packed token 的步长和输出缓冲复用。保留 vLLM 的 0 号填充槽，注意 TileOPs 以 -1 跳过槽。不能在更新卷积后失败重跑。先验证未触及槽、填充区、输出及更新后的状态，再测速度。[KDA](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/linear_attention/kda.py#L136-L165) 也共用这段池处理逻辑，属于其他模型的静态风险，27B 没有 KDA 实测。

## 其他接入组

| 清单项 | 发现 | 处理建议 |
|---|---|---|
| C26 GDN prefill | [vLLM](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2325-L2346) 已在 OOT 调用外提取及写回活跃状态。传给适配器的是批内状态。原版把两个 FP32 门转 BF16，偏移经 `cu.long()` 规范化。[预填充](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_kernels/linear_attention/gdn/prefill.py#L56-L74) 对满足对齐要求的 token 行可直接读取。 | 核对 FP32 门的精度及偏移原 dtype。已是 int64 时不因 `.long()` 复制。不要把 vLLM 原有的状态操作重复归到插件。 |
| L01–L06 GEMM 与投影 | [适配器](../tileops_vllm/adapters.py#L65-L88) 只接连续输入和权重。常规 BF16 路径中 [GEMMFwdOp](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/gemm/gemm.py#L156-L157) 的连续化不复制，`detach()` 共享存储。 | 保持守卫。原生和线性组全图各有 1 个 direct_copy、1 个 memcpy、1 个 indexSelect。B1/B4 分别命中 256 个 GEMV/GEMM 节点，未观察到新增独立拷贝。 |
| C02 SiluAndMul、C11 GemmaRMSNorm | [可选入口](../tileops_vllm/pointwise.py) 限连续激活和残差。[SiLU](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/elementwise/activations.py#L285)、[RMSNorm](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/norm/rms_norm.py#L100-L101) 和[残差归一化](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/norm/fused_add_rms_norm.py#L90-L92) 的转换仅在不兼容的布局上复制。归一化权重未单独检查 stride。 | 没有整池输入。若非连续会回退或整理小权重。参考计算中的 clone 仅用于检查。没有这两组单独替换的性能结论。 |
| C12、C13、C14 门控归一化与 RoPE | 原生回放中每步出现 48 个融合 GDN norm 和 16 个融合 QK norm/RoPE/gate。[门控 norm](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_kernels/norm/rms_norm_gated.py#L250-L276) 已支持部分跨行步长。[RoPE](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/rope.py#L155-L189) 部分原地布局会先复制、旋转再写回。 | 先核对实际入口，防止拆开融合后引入额外操作。模型有子模块不保证实际调用。 |

## 需要防止错误写回的原生入口及其他候选

| 清单项 | TileOPs 约束和风险 | 建议 |
|---|---|---|
| A02、C35 KV 写入 | [PagedKVCacheWriteFwdOp](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/attention/paged_cache_write.py#L79-L95) 允许来源 K/V 有 token 步长，但[目标缓存](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/manifest/spec/attention.yaml#L801-L802) 必须连续且原地更新。交错视图不满足。 | 保留原生写入。若传入 `k_cache.contiguous()` 的副本，更新不会自动回到原池。支持目标缓存步长后再考虑替换。 |
| D02 causal_conv1d_update | [CausalConv1dUpdateFwdOp](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/mamba/causal_conv1d.py#L229-L269) 会整理当前 x，[conv_state](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/manifest/spec/mamba.yaml#L197) 要求连续且可写。[27B 实测](GDN.md#d02-卷积历史由卷积更新) conv_state 步长为 (1703936, 1, 10240)，x 行距为 16384。 | 仍走 vLLM。更新内核需要按实际步长原地写入，不能把临时连续副本当成已更新的池。 |
| C36、C37 稀疏索引 | [FP8LightningIndexerFwdOp](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/attention/fp8_lightning_indexer.py#L88-L114) 对传入的 index_k、scale 等做连续化，未传 scale 时还有量化。若给出整段历史键，每步可能重复处理历史。 | 其他模型的静态风险。核对传入的键范围和量化结果能否复用。 |
| C28、C39 MoE | [FusedMoEExpertsFwdOp 的规格](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/manifest/spec/moe.yaml#L52-L59) 要求专家权重、路由张量等连续。 | 不在稠密 27B 上推断性能。避免每次 forward 对全部专家权重做重排。 |

[复算脚本](../bench/layout_audit.py)读取 [PROFILE.md](../PROFILE.md) 所述旧适配器三组原始 CUPTI 文件。运行 `python -m bench.layout_audit NATIVE_TRACE ATTENTION_TRACE LINEAR_TRACE`。脚本校验输出 ID 与节点顺序。新补丁和不同模型的图不应套用相同的节点归因。
