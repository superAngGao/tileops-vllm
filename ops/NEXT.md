# vLLM 接入待查清单

[算子对照表](README.md) · [逐项源码依据](BOUNDARIES.md) · [27B 实测](LAYOUT.md) · [GDN 复核](GDN.md)

按[两层接入设计](INTEGRATION.md)推进。通用适配用 27B 做验证，[Qwen3.8-Flash-Next 专属融合策略](https://github.com/superAngGao/tileops-vllm/blob/backend/nvidia/ops/FLASH_NEXT.md) 单独评估，不计入 27B 的测量和适配数量。

最新结果见 [27B H200 验证](QWEN_REVIEW.md)。推荐组和全开组分别记录。以下历史测量用于定位差异。

## A01 分页读取的显式选择与验证

分页 GQA 采用[显式后端配置](INTEGRATION.md#attention-explicit)。A02 写入另行跟踪。

- [ ] 在 Python、CLI 和各 worker 核对所选后端与实际读取路径，已有第三方占用 CUSTOM 时不覆盖。
- [ ] 验证未指定后端与显式指定 FLASH_ATTN 时保留原生选择。显式指定插件时对照数值、KV 状态、延迟与吞吐。

## 发布范围与本阶段验收

发布包以覆盖[全表](README.md)为目标。未命中 27B 的入口仍需实现和验证。TileOPs 提供算子及布局支持，插件负责注册、参数映射和写入前回退。发布时按实际算子能力选择实现，不把 27B 模型名作为通用开关。当前实验包仍有限定模型和设备的检查。

本阶段只验证 27B 纯文本 BF16 TP1。模型树中的模块可能被融合路径绕过，不按模块数量计算替换率。检查以下三项。

1. 在真实请求中核对调用、形状、步长和原地更新。融合路径要对比完整计算段，避免重复执行。
2. 在同一 GPU 上用 CUPTI 分开记录内核、额外复制、重排和启动次数。确认状态池和权重未被整块整理。
3. 分开对照预填充和解码，检查生成、别名、状态和 CUDA Graph 回放，再与无插件基线比较 B1/B4 吞吐。保留未通过的结果。

## 27B 上下一轮优先验证

| 入口 | 已知情况 | 下一项验证 | 修改位置 |
|---|---|---|---|
| GEMM 与投影 L01–L06 | 旧 CUDA Graph 复测 B1 +5.7%，B4 −0.5%。Eager 较慢。未观察到额外独立复制 | 分开测预填充与单步解码，按 token 数和矩阵形状对照原生与 TileOPs。固定相同的 GQA 后端 | 先调整插件分派。保留原生权重加载与回退 |
| 门投影 L07 | `in_proj_ba` 权重 [96,5120]，输出列少，目前走原生 | 独立实验中在 MLP 和 QKVZ 上增加 BA，B1 延迟降低 0.50%，B4 增加 0.04%。在插件内复核双流重叠与端到端收益 | 插件白名单和 GEMM 内核选择 |
| KV 写入 A02 | GQA 已直接读物理页，写端当前仍用原生实现 | 先配原生读，检查交错缓存的原地写入、无效槽和写后读顺序。与 A01 组合时禁止重复写 | TileOPs 写算子与插件写入入口 |
| [输入词表 E01](EMBEDDING.md) | 已支持 int32 直接查表。B1/B4 查表耗时下降 54%/69%，整模型吞吐未稳定通过无回退检查 | 保持显式启用，复测 Eager 主机开销 | 插件 OOT，沿用现有 TileOPs 接口 |
| 词表投影 L08 | `ParallelLMHead` 权重 [248320,5120]，head 已命中 | 分开测投影和采样，核对有效词表、padding、logits 精度及首个分歧 token | 只替换投影计算，保留 vLLM 词表管理 |
| SiLUAndMul、GemmaRMSNorm | SiLU 已命中。NVIDIA 的主干归一化是独立模块，GemmaRMSNorm 未命中 | 分别只开一组，比对残差、1+weight 语义、命中次数与延迟 | 插件 OOT 及形状守卫 |
| Gated RMSNorm、QK Norm、RoPE | 原生图中观察到每步 48 次 GDN 门控归一化和 16 次 QK 归一化、旋转及门控融合 | 先查单独替换是否生效，比较完整融合段，检查原地更新和相邻切片 | 优先保留现有融合入口 |

## 混合批次卷积

[`CausalConv1dFwdOp` 混批验证](CONV_PREFILL.md)中，直接读写实际步长并匹配 BF16 乘积舍入后，6 份快照的输出和状态均与原生一致。两个批次的独立计时仍落后，暂时保留原生。后续在 TileOPs 侧优化乘积舍入与短序列执行，插件保留纯预填充融合路径。

## 暂缓替换，统一研究采样入口

**Min-P（`MinPMaskFwdOp`）继续使用 vLLM 原生实现。** vLLM 0.35.0 的 [SamplingStates.apply_min_p](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu/sample/states.py#L94-L103) 没有 `register_oot`。通用 logits processor 在温度缩放前执行，无法直接替代[温度缩放后的 Min-P](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu/sample/sampler.py#L250-L273)。

- **已有验证**　H200 上重放 Qwen3.8-27B 的 36 次原生调用，108 行过滤结果逐元素一致。B4 混合阈值直接调用中位耗时为原生 205.94 μs、TileOPs 215.81 μs。独立捕图的收益不能推算为实际采样收益。
- **后续统一评估**　与 Top-K / Top-P 一起研究采样器扩展入口。保留温度缩放后的执行顺序、全零阈值跳过、请求槽映射和原地写回，再用固定映射复测混批延迟与端到端生成结果。

### Top-K / Top-P 与混合批次

**继续走 vLLM 原生采样。** [Sampler.sample](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu/sample/sampler.py#L286-L357) 先处理温度和 Min-P，再决定是否使用融合采样。FlashInfer 融合路径直接返回 token。显式种子、批内贪心请求或要求返回处理后的 logprobs 等情况会阻止该路径。非融合路径才单独调用掩码函数，再交给 Gumbel 采样。仅替换 `SamplingStates.apply_top_k_top_p` 会漏掉这条常规路径。

在 H200 上以 4 × 248320 FP32 构造输入对照 GPU 掩码函数。单独 K=50 的随机样本一致。单独 P=0.5 的两组样本分别有 15、14 个掩码位置不同，原因尚未定位。联合内核在此版本 SM90 上最多处理 131072 列。现有结论只涉及掩码，未验证替换后生成的 token。

用实际 [get_top_k_top_p](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu/sample/states.py#L105-L121) 方法和模拟请求池复核。只开 K 的请求和只开 P 的请求合批后，得到 `k=[50,248320]`、`p=[1.0,0.5]` 和 `has_topp_only_rows=True`。直接把两个张量传入 [TileOPs](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/src/tileops/_ops/sampling/top_k_top_p_mask.py) 会选择联合内核。即使扩展了词表长度，仍需明确联合路径如何处理逐行关闭 P 的情况。评审时分别讨论入口、掩码语义和词表容量。

## 视觉编码器独立验证

[图文生成](VISION.md) 已验证 C17、C14、C27。继续评估 C27 的 V 整理开销、首 token 延迟和长图回退。

## 发布前另行验证

| 入口 | 已知情况 | 下一项验证 | 修改位置 |
|---|---|---|---|
| 包与运行环境 | 当前只验证 vLLM 0.35.0 单进程、BF16、TP1，TileOPs 单独安装 | 干净依赖安装、多进程 worker 注册、版本兼容和不支持场景回退 | 插件发布与测试流程 |

## GQA 接入复测

主线 `e695df2` 的 wheel `0.1.0.dev2` 配合 TileOPs `a8c7e9ac`，H200、vLLM 0.35.0、Qwen3.8-27B BF16 TP1，仅启用 GQA。两种模式各自与无插件原生进程对照，8 条对话共 126 个 token、5 条定长请求共 160 个 token 均一致。匹配前缀上选中 token 的 logprob 最大绝对差约 0.1052。CUDA Graph 捕获 B1–B4 的物理页调用计数与全部 GQA 调用一致，定长请求每轮有 31 次解码图回放。

| 模式 | 计时次数 | B1 原生 → 插件 tokens/s | B4 原生 → 插件 tokens/s |
|---|---:|---:|---:|
| CUDA Graph | 3 | 62.23 → 63.67 | 241.29 → 243.77 |
| Eager | 1 | 40.21 → 37.54 | 159.87 → 147.18 |

输入 128 个 token，生成 32 个 token，预热两轮。共享 GPU 上的短测用于验证功能。Eager 降幅需在独占设备上增加轮次并交换执行顺序复查。旧版 TileOPs 可能隐式整理整个池，试用时使用上述合并版本。

## 跨模型的布局风险

以下为[静态核对](BOUNDARIES.md)所得。需要目标模型实测才能确定是否影响性能。表格按建议排查顺序排列。

| 入口 | 首先确认 | 修改边界 |
|---|---|---|
| KDA Decode | 共享递推入口是否复制带填充池，展平占位参数是否失败 | KDA 内核独立支持槽距，覆盖多步与回滚 |
| MHA Paged | 逻辑页长是否等于物理页距，三维视图能否描述真实布局 | 读端支持行距、头距及必要的页距，保留原生写入 |
| MLA / DSA Paged | 压缩缓存布局、量化记录和 scale 是否匹配 | 分开验证读端和写端，保持编码与槽映射 |
| 稀疏索引与 TopK | 每步是否反复量化历史 K，分数矩阵是否整块复制 | 新键写入时准备量化结果及 scale，评分与选择分别验证 |
| 共享专家 MoE | TP > 1 时是否逐次拼接 gate/up、整理 down 分片 | 若权重不变，加载分片后一次准备。普通专家路由的 ID 与系数单独核对 |
| Embedding、FP8 GEMM | 查少量词是否整理整张表，常量权重及 scale 是否逐次转换 | 优先按行距读或加载时准备，同时核对共享权重、重载和可写语义 |
| Mamba、GLA、DeltaNet | 实际输入是批内状态还是带槽号的完整池 | 分开处理批距、状态池和末态返回契约 |
| 分页 gather、压缩、索引准备 | 目标切片是否引入额外回写，环形缓存是否按真实槽号更新 | 各自读写内核支持对应步长，检查换批及环绕 |
| 量化拼接、多流残差、卷积、采样 | 激活或裁剪后的 logits 是否触发整段重排 | 只对实际发生复制的入口优化，保持量化组、随机数及有效词表语义 |

## 已有跟踪

- [#3417](https://github.com/tile-ai/TileOPs/pull/3417) 已合并。接入仓直接传递原 K/V 视图和物理页表，保留 vLLM 写缓存。
- [#3419](https://github.com/tile-ai/TileOPs/issues/3419) 跟踪递推状态池、五个输入视图和卷积历史。填充槽与 dt_bias 属于插件。输出预分配及预填充精度留待单独讨论。
