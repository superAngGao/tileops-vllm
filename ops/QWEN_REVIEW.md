# Qwen3.8-27B 算子接入与验证

2026-12-21 · vLLM 0.35.0 · 单卡 H200 · BF16 · TP1 / PP1

## 候选包 dev5

[示例实现](../examples/qwen27/README.md) · [安装验证与调用计数](qwen27-dev5.json)

在安装 wheel 的容器中通过 35 项测试。用 `qwen27-text` 复测，单进程 8 条对话和 5 条定长输出共 286 个生成 token，与此前记录的原生基线逐一相同。独立多进程引擎复测 8 条对话，共 126 个生成 token，全部一致。最小调用示例也已单独执行。运行时沿用包含 GDN 和卷积扩展的 TileOPs 实验构建。

本轮仅核对安装、注册、调用路径与输出。图模式短测每组只计时两次，没有重跑相同 GPU 的原生计时。以下吞吐、视觉与全开实验均为历史记录。

建议文本验证使用 [qwen27-text](../README.md#qwen38-27b-experimental-profile)。General Plugin 在模型构造前注册适配类，配置随 vLLM 传入每个 worker。用户显式指定 `CUSTOM` 选择分页读取，KV 写入、缓存分配和回收由 vLLM 负责。未指定配置时仍仅默认启用合格的 MLP GEMM。

## 历史实验 · dev4 与此前构建

[逐组调用计数、误差和原始计时](qwen27-validation.json) · [全部算子对照表](README.md)

| 运行方式 | 命中的文本位置 | 对话序列一致 | 定长序列一致 | B1 tokens/s | B4 tokens/s |
|---|---:|---:|---:|---:|---:|
| 无插件，FLASH_ATTN | — | 基线 | 基线 | 64.12 | 245.38 |
| `qwen27-text` | 12 | 8/8 | 5/5 | 69.26 | 249.08 |
| 全开实验 `qwen27` | 15 | 7/8 | 5/5 | 69.53 | 246.07 |

同一张 H200 顺序运行，关闭前缀缓存，预填充 Eager，解码 FULL_DECODE_ONLY。定长测试每条请求使用 128 个输入 token、32 个生成 token，预热 2 次后取 7 次中位数。每次验证 31 次回放。此为短测，不能据此保证线上吞吐或无回退。首次遇到部分形状会触发 JIT。全开结果来自同一算子实现的前一轮构建，推荐组用最终 wheel 复测。

文本配置覆盖 E01、L01–L06、L08、C26、D01、D02、A01。8 条对话共 126 个 token，另有 5 条定长输出共 160 个 token。全部 token 一致，已选对话 token 的最大 logprob 绝对差为 0.06624。投影按形状核对，L04、L06 共享形状，按 48+16 的总调用量和模型树确认。LM Head 在解码图外执行。

另起多进程引擎，使用 General Plugin 自动注册并显式选择 CUSTOM。核对 Worker 模型树后重复两批对话，8 条输入和 126 个输出 token 均与原生基线一致。复测脚本见 [bench/worker.py](../bench/worker.py)。

全开实验增加 L07、C02、C12。第 6 条续诗请求在第 5 个生成 token 出现分歧。短序列 Eager 对照中，单独开启任一项均能改变这一位置，组合结果不具可加性。只关 BA 和 SiLU 后，图模式仍有同一分歧。这三项不进入推荐配置。

视觉另用 [单图与双图验证](VISION.md)，只开启 C17、C14、C27。三组 18 个生成 token 一致，最大 logprob 绝对差 0.148。未验证文本和视觉全部同时开启的图文吞吐。

## 实际入口及边界

25 项走查中，18 项分别在上述工作负载中命中。余下 7 项保留原生。编号对应[通用清单](README.md)，补充项是模型执行分支，不能用来计算算子替换率。

| 入口 | 覆盖位置 |
|---|---|
| CustomOp OOT | C02、C14、C17、C26、C27 |
| PluggableLayer OOT | E01、L01–L08、D01、D02、C12。C12 复用 GDN 层传入的回调位置 |
| Attention Backend | A01 |
| 原生普通模块及融合 | [C11 主干归一化](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen3_5/nvidia/model.py#L188-L235)、C13 融合 Q/K 归一化与 RoPE、纯预填充融合卷积 |
| 需要上游能力 | A02 交错 KV 原地写入、混批卷积的槽距和乘积舍入 |
| 暂缓 | Min-P、Top-K / Top-P 仍由 vLLM 采样器处理 |

环境使用 H200 服务器上的 TileOPs 实验构建，含 GDN 预填充求解器、带槽距递推池与卷积更新支持。wheel 只包含适配器。原版 TileOPs 缺少对应能力时会回退，不能照搬命中数。复现步骤见 [README](../README.md#qwen38-27b-experimental-profile)。

## 按模型路径查找

有图像时先编码并合并视觉特征，与文本嵌入一起送入主干。每组 3 个 GDN 层加 1 个 GQA 层，共 16 组。每一层都包含归一化、对应的注意力分支和稠密 MLP。表中公共模块只列一次，预填充、混批和解码是分支。表内“原生”表示本插件未接管。点击编号查看该项依据。

| 路径与编号 | 计算 | 主分类 | 实验组 | vLLM 调用位置 | TileOPs 实现或候选 | 已知事实 | 下一步与验收条件 |
|---|---|---|---|---|---|---|---|
| 视觉 [C17](VISION.md) | 图像分块投影 | 已命中 | `patch` | `Conv3dLayer` | GEMMFwdOp + bias | 保留单个 patch 对应一个位置的带偏置 GEMM，通用 Conv3d 仍走原生。 | 每组一次，首个样本逐元素一致。 |
| 视觉 [C14](VISION.md) | 旋转位置编码 | 已命中 | `rotary` | `ApplyRotaryEmb` | RoPECosSinFwdOp | 只对视觉 Q/K 做 NeoX 旋转，沿用原层 FP32 开关。 | 每组 27 次，首个样本逐元素一致。 |
| 视觉 [C27](VISION.md) | 非因果注意力 | 已命中 | `vision` | `MMEncoderAttention` | GQAVarlenFwdOp | 27 层共用原始图像偏移，未额外打包 V。 | 验证了单图和双图。TileOPs 内部仍会整理 V。 |
| 主干 [E01](EMBEDDING.md) | 输入词表查找 | 已命中 | `embedding` | `VocabParallelEmbedding` | EmbeddingFwdOp | 直接使用 int32 ID 和原权重。126 个生成 token 及对应 logprob 一致。 | 保留可选。B1、B4 查表加速比为 2.18、3.19，整模型收益波动，复测直接执行开销。 |
| 主干 [C11](INTEGRATION.md) | 主干与末端归一化 | 未命中 | `norm` | `Qwen3_5RMSNorm` | RMSNormFwdOp / FusedAddRMSNormFwdOp | NVIDIA 的主干 Qwen3_5RMSNorm 直接继承 nn.Module，Q/K 走融合分支。 | GemmaRMSNorm OOT 未进入实际计算，保留原生。 |
| GDN [L03](INTEGRATION.md) | QKVZ 投影 | 已命中 | `proj` | `in_proj_qkvz` | GEMMFwdOp | 输出宽度 16384，卷积读取其中 10240 列，保留原步长。 | 分别测预填充和解码。保持切片为视图，与 BA 双流一起计时。 |
| GDN [L07](NEXT.md) | BA 门投影 | 已命中 | `ba` | `in_proj_ba` | GEMMFwdOp | 权重 [96,5120]，只包装 in_proj_ba，并行流由 vLLM 选择。 | 保留为实验组。 |
| GDN [补充 1](CONV_PREFILL.md) | 纯预填充融合卷积 | 研究入口 | 原生 | `gdn_prefill_conv` | CausalConv1dFwdOp 仅覆盖卷积 | 纯预填充命中融合调用，同时准备 Q、K、V 和门值。 | 保留融合段。只有覆盖全部产物且历史只更新一次时才评估替换。 |
| GDN [补充 2](CONV_PREFILL.md) | 混批卷积 | 需改 TileOPs | 原生 | `causal_conv1d_fn` | CausalConv1dFwdOp | 带步长和 BF16 乘积舍入的临时原型在 6 份快照上一致，两组仍慢。 | 保留原生。若推进，优化短序列与舍入，支持带槽距历史。混批中的解码行不能再做 Update。 |
| GDN [D02](INTEGRATION.md) | 纯解码卷积 | 已命中 | `decode+conv` | `causal_conv1d_update` | CausalConv1dUpdateFwdOp | 借用解码层入口。宽度 4、BF16、无偏置、SiLU，原地推进历史。 | 依赖带步长的 Update 和 round_products。能力不足先回退，写入后不重跑整层。 |
| GDN [C26](PROGRESS.md) | 分块预填充递推 | 已命中 | `gdn` | `ChunkGatedDeltaRule` | GDNFwdOp | 本地构建支持 FP32 门和设备序列偏移。vLLM 收集初态、写回末态。 | 固定 Triton 分支和求解器版本，验证续算和组合吞吐。单开 C26 未通过无回退检查。 |
| GDN [D01](PROGRESS.md) | 单步解码递推 | 已命中 | `decode` | `QwenGatedDeltaNetAttention` | GDNFwdOp | 直接使用带槽距的 FP32 池。用池视图与槽号平移处理空槽 0。 | 依赖池原地更新能力，复核填充行、输出别名与写入顺序。排除推测解码。 |
| GDN [C12](NEXT.md) | 门控归一化 | 已命中 | `gated` | `QwenGatedDeltaNetAttention` 回调 | RMSNormGatedFwdOp | NVIDIA 通过构造参数传入门控归一化，由 GDN 层适配该回调。 | 保留输出别名。权重 128 列，Z 可能触发整理，结果需回写。 |
| GDN [L04](PROGRESS.md) | 输出投影 | 已命中 | `proj` | `out_proj` | GEMMFwdOp | 权重 [5120,6144]。旧组合中加入该项，B4 延迟增加约 1.35%。 | 按层名与 GQA 输出分开统计，检查重叠和组合收益。 |
| GQA [L05](INTEGRATION.md) | QKV 投影 | 已命中 | `proj` | `qkv_proj` | GEMMFwdOp | 输出宽度 14336。保留门及 Q/K/V 的原排列。 | 分开核对投影计时、下游融合与缓存写入。 |
| GQA [C13](NEXT.md) | Q/K 归一化与旋转 | 研究入口 | 原生 | `MRotaryEmbedding / 融合分支` | RoPEFwdOp 仅为候选 | 融合路径同时处理 Q/K 归一化、旋转和门。只注册基类可能不命中。 | 保留融合段。先确认多轴位置、部分旋转、门值和 V 别名。 |
| GQA [A02](NEXT.md) | 写入 KV 缓存 | 需改 TileOPs | 原生 | `do_kv_cache_update` | PagedKVCacheWriteFwdOp | 写端要求连续目标。实际 K/V 是交错池视图，写入连续副本不能更新原池。 | 如要替换，先支持交错目标原地写。先配原生读验证空槽、写后读次序及每步只写一次。 |
| GQA [A01](NEXT.md) | 分页读取 | 已命中 | `gqa` | `FlashAttentionImpl.forward` | GQAPagedFwdOp | 直接读物理页号和 K/V 视图。保持原生分配与写入。 | 显式选择 CUSTOM 后端。复测非连续物理页、尾页和输出复制，不重复追加。 |
| GQA [L06](PROGRESS.md) | 输出投影 | 已命中 | `proj` | `o_proj` | GEMMFwdOp | 与 L04 权重形状相同。旧实验单独增加此项时 B4 接近持平。 | 按调用位置拆分计数，单测与组合各自比较。 |
| MLP [L01](INTEGRATION.md) | 门与上投影 | 已命中 | `gemm` | `gate_up_proj` | GEMMFwdOp | 默认组。合并投影宽度 34816，复用未量化 BF16 权重。 | 验证真实批量的预填充和解码，不重排权重。 |
| MLP [C02](INTEGRATION.md) | SwiGLU 激活 | 已命中 | `silu` | `SiluAndMul` | SiLUAndMulFwdOp | 可选 CUDA 分支，二维连续 BF16，按 34816 列对半切分。 | 单开核对调用与精度，再与前后投影联测。保留为实验组。 |
| MLP [L02](INTEGRATION.md) | 下投影 | 已命中 | `gemm` | `down_proj` | GEMMFwdOp | 默认组。将 17408 列投回 5120 列，保留原层切分与偏置处理。 | 保持相同注意力后端，检查 B1、B4 及整体吞吐。 |
| 输出 [L08](NEXT.md) | 输出词表投影 | 已命中 | `head` | `ParallelLMHead / _apply_head` | GEMMFwdOp | 未量化 TP1 词表投影。采样、裁剪和不同 head_dtype 分支沿用 vLLM。 | 在图外核对单行和多行调用。 |
| 输出 [补充 3](NEXT.md) | Min-P 过滤 | 研究入口 | 原生 | `SamplingStates.apply_min_p` | MinPMaskFwdOp | 重放 36 次共 108 行一致。B4 混合阈值直接调用从 205.94 增至 215.81 μs。 | 暂缓。保留温度缩放后的顺序、全零跳过、请求槽映射和原地写回。 |
| 输出 [补充 4](NEXT.md) | Top-K / Top-P | 研究入口 | 原生 | `Sampler._sample_random` | TopKTopPMaskFwdOp | 融合采样可绕过掩码。单独 P 两组各差 15、14 个位置。联合上限 131072 列，小于 248320。 | 与 Min-P 统一研究。分开验证按行关闭 P、混批、词表上限和抽样一致性。 |
