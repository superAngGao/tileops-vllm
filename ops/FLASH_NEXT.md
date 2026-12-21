# Qwen3.8-Flash-Next 跨模块融合

设计讨论稿。按 TileOPs `92e532a8` 和 vLLM 0.35.0 `4cc0dd4c` 的 NVIDIA 路径核对源码，未做 GPU 接入测试。这里讨论的是 `qwen4_exp_text` 的四路残差、GDN、索引稀疏注意力（QSA）与 MoE，和 27B 稠密模型分开验收。

## 现有 Layer OOT 能覆盖哪些融合

在 [Flash-Next 的六个专用解码算子](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/models/qwen3_8_flash_next/ops.py#L51-L73)中，只有融合 GDN 找到了能覆盖整段计算的现成 Layer OOT 入口。这里按算子类计数，两个 MoE 实现互为备选，普通 GEMM 和 Top-K 等辅助算子另计。判断时先查[构造函数是否查询 OOT 注册表](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/custom_op.py#L32-L66)，再检查该层能否拿到全部输入，并按原约定交付输出和状态。

| TileOPs 算子 | vLLM 中覆盖该计算的位置 | 现有入口与处理建议 |
|---|---|---|
| `FusedGatedDeltaNetDecodeFwdOp` | `QwenGatedDeltaNetAttention` | [基类继承 PluggableLayer](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/base.py#L22)。复用一个 OOT 子类，在输入投影前分流，保留原生输出投影。状态适配仍需验证。 |
| `GatedResidualMixFwdOp` | `GatedResidual.mix` | [GatedResidual 是普通模块](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/hyperconnection.py#L61)。内部 Linear 拿不到归一化前的四路输入。可在模型插件内局部替换 mix，保留 combine_and_mix。 |
| `GatedResidualProjectionFwdOp` | 分支输出投影到残差注入 | [外层 Decoder](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/model.py#L327-L355) 持有四路残差和注入 logits。单独替换输出投影无法取得二者。 |
| `IndexedAttentionDecodeFwdOp` | `Qwen4ExpQSAAttention` | [该层直接创建 QSA 实现](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/qsa.py#L826-L835)，现有 CUSTOM GQA 后端不生效。先保留原生分页读写。 |
| `IndexedMoEResidualFwdOp`、`MoEResidualMergeFwdOp` | MoE 输出与四路残差合并 | [MoE 调用](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/model.py#L354-L371) 只收到分支输入，注入信息留在 Decoder。提前合并时须处理下游消费者。 |

[外层 Decoder 直接继承 nn.Module](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/model.py#L199)，不能直接调用 `Qwen4ExpDecoderLayer.register_oot`。在不修改 vLLM、不打运行时补丁的前提下，建议只在需要改动这些普通模块时用 ModelRegistry 选择模型子类。仍可复用原模型的加载器、调度和缓存管理。

### 融合 GDN 的首轮验证

1. [现有适配器](../tileops_vllm/compat.py) 限定 `qwen3_5_text`、隐藏宽度 5120。[Flash-Next 默认配置](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/models/qwen3_8_flash_next/config.py#L13-L51) 为 `qwen4_exp_text`、宽度 2560、sigmoid 门。单列判定，避免放宽整个 27B 配置。复用 [TileRecurrent](../tileops_vllm/adapters/gdn.py#L190)，避免为同名类注册第二次。
2. 先测单请求、单 token、BF16、TP1、无量化且无推测解码。提前准备 [Q、K、V、Z、B、A 顺序的权重](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/models/components/gated_delta_net.py#L154-L159)。融合输出已做门控归一化，只调用 `out_proj`，跳过会重复归一化的 [`_output_projection`](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1390-L1402)。
3. [vLLM 状态池](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/mamba_utils.py#L279-L288) 每槽是 `[H,V,K]`，[融合内核](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/src/tileops/_kernels/sequence_modeling/gated_decode.py#L456-L472) 按 `[0,H,K,V]` 读写。K 和 V 均为 128，形状相同会掩盖转置错误。用非对称初态、非零槽、连续两步和切换槽位验证。核对卷积历史、递推状态及未选槽。现有融合接口没有槽号参数，不能直接传整池。若依赖打包与写回，计入整层延迟，另测 CUDA Graph 回放换槽。

## 先看跨层传递的值

[TileOPs 的 decode_fused](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/models/qwen3_8_flash_next/layers.py#L451-L515) 串联多个公开算子。可选的 PLE 先执行。注意力分支完成输出投影时就把结果注入四路残差，MoE 结束时再次完成注入，返回更新后的 `h`。

[vLLM 的 Qwen4ExpDecoderLayer](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/model.py#L298-L371) 会返回 `(hidden_states, mlp_out, injection)`，将最后一次注入推迟到下一层。[下一次 combine_and_mix](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/hyperconnection.py#L252-L277) 可以把它和归一化一起做。下一层有 PLE 时须先合并再加 PLE。另有 [DeepStack、流水线边界和末层 mixer](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/model.py#L615-L665) 消费待合并结果。对比两边输出时，要先将原生三元组按原生 combine 还原为同一时刻的四路状态。

因此第一轮保留原生三元组。若将来采用整层提前注入，需同时调整消费端，标识该分支已合并。不能把更新后的 h 再配上原来的 mlp_out 和 injection，也不能直接对所有调用方返回空值。末层当前直接调用 combine_and_mix。

## 按融合范围选入口

另有一个通用辅助算子 `FusedTopKFwdOp`，仅在打包专家路径的 `decode_topk` 中使用。vLLM 的 [FusedTopKRouter](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py#L243-L261) 和 [MegaMoE](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/mega_moe.py#L403-L415) 直接调用函数。不能在该函数上用 Layer OOT。若模型插件重组打包专家分支，可在分离共享专家分数后显式调用它。

| 目标 | 建议接入位置 | 必须核对的行为 |
|---|---|---|
| GatedResidualMixFwdOp | 先重放没有待合并项的 [GatedResidual.mix](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/hyperconnection.py#L237-L250) | 核对 [权重缩放与拼接](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/models/qwen3_8_flash_next/loader.py#L108-L122)、padding、门控原始 logits 和 BF16 舍入。单独替换 mix 不覆盖 combine_and_mix |
| FusedGatedDeltaNetDecodeFwdOp | 复用现有 QwenGatedDeltaNetAttention OOT，在 [输入投影之前](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1453-L1486) 分流，第一轮保留 vLLM 的 out_proj | [算子](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/src/tileops/_ops/sequence_modeling/gated_decode.py#L155-L210) 已含 QKVZ、BA 投影、卷积、递推、门控归一化。现有 _forward_core_decode_non_spec 太晚。检查权重顺序、门函数、状态方向和槽距，原位推进一次。不能直接将整个池传作单请求状态 |
| GatedResidualProjectionFwdOp | 在输出投影前取未投影分支，和当前四路 h、注入 logits 一起处理 | 跨越 attention 与残差模块，需跳过原生 out_proj 及对应 combine。比较时包含后续 mix，避免漏计失去原生融合的成本 |
| IndexedMoEResidualFwdOp 或 MoEResidualMergeFwdOp | 先保留原生 MoE，后续在解码层与下一层交界处理 | [打包版本](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/models/qwen3_8_flash_next/loader.py#L62-L70) 追加共享专家，Top-K 只选路由专家。按实际权重加载及重载校验，避免重复打包。未打包版本需要分离的共享、路由结果。两者均不能直接套用分片专家 |
| IndexedAttentionDecodeFwdOp | [QSA 专用路径](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/qsa.py#L826-L835)，区别于 27B 的通用 GQA Backend | [TileOPs](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/src/tileops/_ops/sequence_modeling/indexed_attention_decode.py#L48-L76) 直接更新每请求 K/V，而 [vLLM](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/qsa.py#L1001-L1056) 用槽映射，准备分支可能已写 KV。需对齐索引块编码、页表、缓存格式和写入时机。保留原生直到可直接访问，不按步收集整池 |

## Fusion Pass 能否避免注册新模型

[当前方案](INTEGRATION.md#general)优先通过模型插件组织跨层融合，保留 vLLM 的编译优化。以下只讨论可复用局部模式的备选路线。若要试验，先用一个只记录图的 Pass 检查可见范围，再决定是否替换。Fusion Pass 是改写手段，可以实现通用融合，也可以识别 FlashNext 特有的计算。Python 层级不决定图边界。只要目标计算及所需输入在同一张可改写的图里，且替换后所有消费者拿到相同的张量和状态，就可以跨模块匹配。

**先证明能拿到图。** 此版本的 [NVIDIA 文本主干](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/model.py#L424-L445) 没有 [AMD 版本](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/amd/model.py#L400-L411) 的 `@support_torch_compile` 标注。不能假设只设置 [inductor_passes](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/compilation.py#L742-L747) 就能看到目标层。[现有 27B benchmark](../bench/run.py#L65-L83) 使用 mode=0 的 CUDA Graph 路径，不能用于证明编译 Pass 命中。先记录实际编译模式、[Pass 回调](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/compilation/backends.py#L939-L958) 次数、图中的操作和输出使用者。独立编译一个函数能测可行性，仍须在真实引擎验证。

| 候选 | 图改写的条件 | 建议 |
|---|---|---|
| HC mix | 第一层或 PLE 后没有待合并残差，且 [mix](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/hyperconnection.py#L237-L250) 的归一化、两路投影和门控都可见 | 先试 [GatedResidualMixFwdOp](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/src/tileops/_ops/sequence_modeling/gated_decode.py#L40-L96)。透传 h，替换 mixed 与原始 injection logits。核对权重 1/S 缩放、补齐行、输出形状和舍入 |
| 投影与 HC | 图中连续出现输出投影和下一次 combine_and_mix，未跨通信，且能保留全部中间值的用途 | 候选改写为 Projection + Mix，保留更新后的四路状态、下一分支输入和 logits。原生 combine 已融合 norm，需比较整段耗时 |
| GDN | [核心调用](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L3029-L3050) 是自定义算子，内部通过上下文取状态 | 可匹配整个节点，不能直接匹配节点内部的卷积和递推。替换若包含前置投影，还需处理状态槽、原地写入及输出别名。优先评估已有层级 OOT |
| QSA 与 MoE | 页表写入或专家通信、延迟残差的消费者必须全部保留 | 图改写无法自行解决缓存布局和分片权重差异。只有等价条件可验证时才替换。跨层输出需改约定时再考虑模型级接入 |

[分图设置](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/compilation.py#L636-L650) 会影响 Pass 的可见范围。先按 FX 切图时，Pass 无法跨已分开的图匹配。将分区推迟到 Inductor 生成代码时能保留更多节点，但不会展开不透明算子。只为已验证的单 token BF16 解码做替换，不能把首轮样本形状当作动态图的永久约束。未匹配时保留原图。

## 最小验证方案

1. 用单层真实形状的 BF16 权重和 vLLM 中间张量，先测单请求、单 token 的普通解码。根据 [TileOPs 模型限制](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/models/qwen3_8_flash_next/model.py#L17-L24) 选择 SM90 且至少 132 个 SM。先测无状态 mix，再测 GDN。分别在独立状态副本上运行，写入前决定回退，写入后禁止重试。
2. 沿用 [单层测试](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/tests/models/test_qwen3_8_flash_next_fused.py#L27-L95) 的预填充、连续解码、重载和 CUDA Graph 回放，另加 vLLM 对照。核对有效输出、四路残差、未选槽不变和跨步状态。增加普通层接 PLE、普通层接末层等边界。实测延迟包含权重和状态适配的运行时成本。
3. 若跨模块融合有收益，优先由模型插件组织实验。该类和 NVIDIA GatedResidual 目前是普通 nn.Module，[模型直接构造层](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/model.py#L465-L476)。仓外原型通过 [ModelRegistry](https://docs.vllm.ai/en/v0.35.0/contributing/model/registration/) 注册独立实验模型，复用 vLLM 模块、加载器与缓存管理，仅改造相关层和返回值消费点。保留原架构作为基线。没有证据表明需要替换 Platform 或 Worker。

第一轮不承诺整模单卡、TP/EP、混批、推测解码或端到端收益。模型级约定由接入仓协调，通用算子和设备分派留给 TileOPs。
