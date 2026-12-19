# GDN 接入复核清单

> 下表保留旧插件的定位结果。D01、D02 和 C26 的本地实现、回退条件与 27B 复测结果见[本地验证报告](PROGRESS.md)。[复测数据](gdn_validation.json)同时保留独立进程和同一引擎的对照。

[TileOPs #3419](https://github.com/tile-ai/TileOPs/issues/3419)（[正文快照](GDN-issue.md)）共四步。分页 GQA 直接读取 KV 页已由 [#3417](https://github.com/tile-ai/TileOPs/pull/3417) 完成，后续依次跟踪 D01.1 递推状态池、D01.2 输入视图和 D02 卷积历史。对照 [TileOPs 97dff3e4d](https://github.com/tile-ai/TileOPs/tree/97dff3e4d/src/tileops) 和 [vLLM 0.35.0 的单步递推](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py#L295-L341)。[完整算子表](README.md) · [历史测量口径](LAYOUT.md) · [逐次记录](../bench/layout_audit.json)

| 项目 | 旧插件 B1 / B4 每层 µs | 问题归属和下一步 |
|---|---:|---|
| D01.1 状态池槽距，已记录 | 11.36 / 30.50 | 主仓性能候选。旧插件为活跃槽提取、掩码、散写。主仓直接收带填充的池时还有整池复制与回写，二者不可叠加。优先处理单步、非推测、按槽更新的 GDN Decode |
| D01.2 五个输入视图，待讨论 | 0 / 9.40 | 主仓性能候选。卷积结果和门投影的切片在 decode 入口被打包。保留现有参数，先支持行内紧排、行间有间隔的视图 |
| D01.3 填充判断及输出掩码 | 4.52 / 5.27 | 先查插件。vLLM 的 packed decode 在槽号 ≤0 时输出零并跳过更新，TileOPs 允许有效槽 0，-1 跳过但不保证输出零。只在适配边界转换，不能全局改 0 的语义。核对图补齐、批内无效槽和尾部无效行的区别 |
| D01.4 输出缓冲，留到最后 | 0.95 / 1.06 | 插件最后一次写到 `core_attn_out`。主仓有标准 `buffer: out` 机制，GDN 多分支契约最后讨论。不能将掩码开销全算在复制上 |
| D01.5 类型转换 | 1.47 / 1.48 | 插件对 `A_log`、`dt_bias` 调用 `.float()`。[规格](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/manifest/spec/linear_attention.yaml#L101-L116) 要求 FP32。已核实只有 `dt_bias` 从 BF16 转为 FP32。建议插件在加载后准备一次，重载后刷新 |
| C26 预填充 | 仅测数值 | 原生舍入两个门仍为 8/8。只切换每层输出就能复现短诗第 5 个 token 分歧，只切换末状态未复现。默认保留原生，详见下文 |
| D02 卷积 | 仅测布局和数值 | 原池无法按当前更新内核合并后两维，紧排副本的 6 组活跃槽历史均匹配。保留原生卷积及其融合预填充路径 |

以上数值为旧版 Qwen3.8-27B BF16 TP1 在 H200 上的 CUDA Graph 记录，按回放对 48 层取平均，再对 5 次回放取中位数。B4 旧路径 53.37 µs，包括在提取后的紧排状态上计算的 5.63 µs。原生为 7.58 µs。分项独立取中位数，不能以减法预测新实现耗时。测试未分开记录每个 Python 参数名。

## D01.1 让单步递推按实际槽距读写

[已有状态池设计](https://github.com/tile-ai/TileOPs/pull/2993) 支持 `state_indices`。池为 FP32 `[P,48,128,128]`，逻辑槽长 786432，实际槽距 851968 个元素。当前[共享入口](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/_ops/linear_attention/_delta_rule.py#L44-L93) 可复制整池再写回。[单步程序](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/_kernels/linear_attention/delta_decode.py#L654-L669) 按紧排张量寻址。建议从实参读取槽距，传给支持的内核并纳入编译键，保留原池别名。KDA、预填充和回滚仍走原路径。

验收时固定活跃数，改变池容量。对照紧排和带填充状态池，核对编译程序收到的实际指针、有效槽数值、未选槽、填充区和返回对象。仅断言返回对象相同不能排除中间复制。

## D01.2 让 Decode 直接读取投影切片

[原生读端](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py#L484-L509) 分别取 QKV、a、b 的行距。以本插件的分开投影为例，复现布局可用下列视图。步长以元素计，实际实现应从输入获取。

```python
# packed 是卷积输出 [B, 10240]，ba 是紧排门投影 [B, 96]
q, k, v = packed.split([2048, 2048, 6144], dim=-1)
b, a = ba.chunk(2, dim=-1)
q = q.view(-1, 1, 16, 128)
k = k.view(-1, 1, 16, 128)
v = v.view(-1, 1, 48, 128)
g, beta = a.unsqueeze(1), b.unsqueeze(1)
```

上述紧排 packed 的 B4 隔离测试中，q/k/v 行距均为 10240，实际行宽为 2048/2048/6144。D02 实测原生卷积复用 x，切片继承行距 16384，两种布局都要覆盖。示例的两门行距为 96，行宽各 48。B1 只有一行，即使行距很大也可能已满足连续判定。其他模型的门投影行距可以不同。

[已有 SM90 预填充实现](https://github.com/tile-ai/TileOPs/pull/3193) 给出了判断行内布局和对齐的先例。[Decode 入口](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/_kernels/linear_attention/gdn/decode.py#L144-L174) 仍同时整理五个输入。单步 `[B,1,...]` 应检查第 0 维行距，不能直接照搬预填充 `[1,T,...]` 的第 1 维。原始门与已变换门的含义也要保留。只传实际步长和切片地址，暂不要求新的 packed QKV 公共接口。

固定紧排池，单独切换紧排输入与切片输入，再与带填充池组合。覆盖 B1/B4、对齐与错位切片、固定形状交替布局、乱序槽和图回放。比较输出、更新后状态、入口指针和独立复制节点，避免把状态池收益归给输入布局。

### H200 后台隔离检查

合成输入，单步、value-major、原始门和 Q/K 归一化。B4 使用槽 [6,2,4,1]，池槽距为 786432 或 851968。每项预热 4 次，另取 5 次 CUDA Graph 回放的 CUPTI 节点时长之和的中位数，单位 µs。紧排输入的整理发生在计时外。此处只测 Op，未包括插件掩码、卷积、输出复制和模型其余部分。两种输入通过单次更新的输出、整池状态、别名及填充检查。短测仅用于定位复制。

| 实现，B4 | 状态池 | 紧排输入 | 投影切片 | GPU 节点数 |
|---|---|---:|---:|---|
| 主仓 97dff3e4d | 紧排 8 槽 | 6.592 | 16.319 | 1 → 6 |
| 主仓 | 带填充 8 槽 | 47.616 | 62.368 | 3 → 8 |
| 主仓 | 带填充 32 槽 | 176.032 | 190.398 | 3 → 8 |
| 主仓 | 带填充 128 槽 | 667.613 | 682.460 | 3 → 8 |
| 服务器已有槽距实验版本 | 带填充 128 槽 | 6.528 | 16.192 | 1 → 6 |

B1 主仓紧排池、切片输入为 2.752 µs，1 个节点。B4 即便池紧排，切片也比紧排输入多 5 个节点。带填充的池与切片打包需要分开处理。实验版本用于交叉检查，未确认与仓库补丁逐文件一致。

## D01.3 填充槽与 D01.4 输出写入

[vLLM 构造解码元数据](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/gdn_attn.py#L800-L814) 时会用 NULL_BLOCK_ID 补尾行。[原生 packed decode](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py#L297-L306) 对槽号 ≤0 跳过状态读写、把输出置零。仅讨论已送入递推的行。超出本次处理范围的输出尾部不需要额外清零。

[TileOPs 约定](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/manifest/spec/linear_attention.yaml#L62-L72) 中 0 是正常物理槽，-1 跳过，输出未定义。保留原生卷积的槽号，只有传给 TileOPs 的状态池索引才把 ≤0 映为 -1。对当前路径，不能仅靠切片或 Python 捕获时判断永久跳过填充逻辑。不要每层读取 GPU 标量来判断是否存在空槽。

**隔离检查**　H200，主仓 97dff3e4d，BF16、B4、8 槽紧排池、紧排输入。直接传 0 确实更新了第 0 槽。映射后，在同一张图上依次回放 [6,2,4,0]、[6,0,0,0]、[0,0,0,0] 和 [6,2,4,1]。前三组掩码前分别观测到 6144、18432、24576 个非零填充输出元素。其数值不属于接口保证。掩码后输出为零，有效行与对应的无填充调用一致，未选物理槽保持不变。该检查手动更换图输入，不是 vLLM 实际调度发生补齐的频率统计。

**先改插件的候选**　原先 `where` 生成临时张量后再复制到输出。可以预备同设备、同 dtype 的标量零张量 `zero`，让 `torch.where(valid.view(n,1,1), y[:,0], zero, out=core_attn_out[:n])` 一次写入。只在输出形状、dtype、别名和推理条件满足时使用，保留对槽号和状态的保护。H200 隔离试验中，5 次全有效 B4 回放的递推后 GPU 节点时长之和中位数为 6.240 → 4.384 µs，整张小图 8 → 6 个节点。时间不含递推前的槽号转换，尚未在模型中加入此改动。

**主仓讨论点**　若希望只在递推时处理填充，可评估让单步 pooled decode 在 -1 时明确定义输出为零。需要同步明确规格和参考实现，检查紧排、带槽距、混合及全填充输入。不要更改 0 的含义，也不要自动扩展到推测解码、KDA 或 Prefill。

## D01.5 只有 dt_bias 发生逐层类型转换

vLLM 0.35.0、Qwen3.8-27B BF16 TP1，H200。加载真实权重后，用 `LLM.apply_model` 遍历全部 48 层，在每层比较 `p.data_ptr()` 和 `p.detach().float().data_ptr()`。本次参数探针使用 eager 引擎，另对取出的参数做独立的 CUDA Graph 检查。

| 参数 | 加载后 dtype 和形状 | 转换后共享地址 | 结论 |
|---|---|---:|---|
| A_log | FP32 [48] | 48/48 | 不产生额外复制 |
| dt_bias | BF16 [48] | 0/48 | 每次调用产生新的 FP32 结果 |

[参数构造](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L834-L845) 中两者 dtype 的来源不同。[vLLM 原生内核](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py#L323-L330) 在加载参数后转 FP32。[插件](../tileops_vllm/adapters.py#L252-L253) 在调用 TileOPs 前转换，符合当前规格。旧 B1/B4 各 5 次回放、每次 48 层，每个递推区间均有一个带 LoadWithCast 的复制。独立对照取第一层两参数相加、写入同一目标，逐次转换与预先转换后复用的数值完全一致，5 次回放分别为 15 和 10 个节点，差异为每次一个类型转换节点。没有测量整机收益。

建议优先在插件完成。权重加载、分片与设备放置完成后，捕获前生成每层独立的非持久 FP32 缓冲，保留原参数。48 层共 9216 字节有效载荷。权重重载时按原地址刷新，设备、布局或地址变化时重新检查图的有效性。不要在模型构造时缓存尚未加载的初值。不影响每个 token 都变化的 g 和 beta，C26 另查。

## C26 预填充的门精度与吐词分歧

vLLM 0.35.0 在进入 Triton GDN 之前准备门。D02 实测的纯预填充命中 [gdn_prefill_conv](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/ops/gdn_prefill_conv.py#L79-L109)，直接输出 FP32 门。分开执行卷积与后处理时由 [fused_post_conv_prep](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/third_party/flash_linear_attention/ops/fused_gdn_prefill_post_conv.py#L149-L164) 计算对数衰减 g 和更新强度 beta，两个结果均为 FP32。它们随 token 变化，无法像 dt_bias 一样预先缓存。[TileOPs 规格](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/manifest/spec/linear_attention.yaml#L101-L113) 将两者与 QKV 绑定到同一 dtype，所以 [旧适配器](../tileops_vllm/adapters.py#L147-L158) 在这里做 BF16 舍入。[状态提取与写回](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2325-L2346) 由调用方负责。

H200，Qwen3.8-27B BF16 TP1，eager，禁用前缀缓存。[8 条提示](../bench/run.py#L9-L18) 分两批，每批 4 条。固定原生轨迹，逐层复用相同输入，分别克隆初始状态，统计 2 × 48 次调用相对于原生结果的相对 L2 中位数。另让每种方案独立生成最多 12 个 token，保持 Decode 原生，按整条生成前缀比较。门舍入对照将 FP32 转 BF16 再转回 FP32，保留 vLLM 原有的内核与输入类型。

| Prefill 变体 | 输出 | 末状态 | 前缀一致 |
|---|---:|---:|---:|
| 原生仅舍入 g | 0.001217 | 0.000955 | 8/8 |
| 原生仅舍入 beta | 0.002991 | 0.002853 | 8/8 |
| 原生同时舍入两者 | 0.003056 | 0.002921 | 8/8 |
| 主仓快照及旧实验版，BF16 门 | 0.003702 | 0.003036 | 7/8 |
| 旧实验版 TileOPs，FP32 门 | 0.003923 | 0.003368 | 7/8 |

两种实验路径均在短诗第 5 个 token 分歧。实验版的 FP32 门可能改变内核选择，不能用这两行相减来衡量门精度的独立贡献。

### 分开替换每层的返回值

用未修改的 97dff3e4d 复测。每层分别用同一份当前输入调用两个实现，选取各自返回值组合，后续层按组合后的实际结果继续执行。下表记录短诗第 5 个 token 的 logprob 差（96663 减 96432），前 4 个 token 一致。

| 输出 y | 末状态 | 差值 | 选中 token | 前缀一致 |
|---|---|---:|---:|---:|
| vLLM | vLLM | +0.250 | 96663 | 8/8 |
| vLLM，两门舍入 | vLLM，两门舍入 | +0.250 | 96663 | 8/8 |
| TileOPs | TileOPs | 0.000 | 96432 | 7/8 |
| TileOPs | vLLM | 0.000 | 96432 | 7/8 |
| vLLM | TileOPs | +0.125 | 96663 | 8/8 |

本例中只替换每层输出就能复现分歧。只替换每层末状态也会缩小候选差距。上游隐藏状态随输出改变，混合路径中原生内核计算的末状态也可能与全原生轨迹不同。相同舍入输入下对比 TileOPs 与原生，输出和末状态的相对 L2 中位数仍为 0.003592、0.002881。现有证据无法判定哪个实现更准确，或具体在哪一步引入差异。

建议插件默认保留原生 Prefill。对需要替换的场景，优先用固定输入和高精度递推参考核对每层输出，单独验证末状态。首批 cu_seqlens 为 int32，调用时转 int64，属于另一项适配开销。以上为数值核对，未测吞吐。

## D02 卷积历史由卷积更新

当前 [插件](../tileops_vllm/adapters.py#L225-L236) 仍用 [vLLM 原生单步卷积](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2659-L2685)。卷积宽度为 4，卷积池保存各通道最近 3 个原始输入，递推池保存 GDN 矩阵状态。两者各自读写，不能让 D01 再更新一遍卷积历史。

H200、Qwen3.8-27B、BF16、TP1、vLLM 0.35.0、eager、128 个缓存块。B1/B4 各用每请求 128 个输入 token，生成 4 个 token，无推测、无前缀缓存。步长单位为元素。

| Decode 输入 | shape | 实测 stride | 紧排 stride |
|---|---|---|---|
| conv_state | [128, 10240, 3] | (1703936, 1, 10240) | (30720, 3, 1) |
| x | [B, 10240] | (16384, 1) | (10240, 1) |
| weight | [10240, 4] | (4, 1) | (4, 1) |

[原生卷积](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/ops/causal_conv1d.py#L1222-L1237) 使用实际步长。本次转置只改变视图，原生返回值与 x 共用地址。TileOPs [规格](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/manifest/spec/mamba.yaml#L197-L200) 要求可写历史连续。[两条更新内核](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/_kernels/mamba/causal_conv1d.py#L736-L914) 都调用 `conv_state.view(P, -1)`。这里槽之间有间隔，槽内也是通道连续、时间跨 10240 个元素。仅增加槽距参数仍无法合并后两维。[更新入口](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/_ops/mamba/causal_conv1d.py#L252-L269) 对 x 做连续化，在 B4 会复制，在 B1 可直接复用。

两种批量均观察到 48 次 [gdn_prefill_conv](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2078-L2109) 和 144 次单步卷积。以池地址与槽号组合区分，48 组各调用 1 次融合预填充、3 次单步更新。B4 一组实际槽号为 [4, 5, 9, 13]。逐次检查预填充后保存输入末 3 行，单步更新后保存旧历史末 2 行和当前输入。每种批量各 192/192 次匹配。对每种槽号组合首次调用抽查整个逻辑池，只有指定槽变化。

B1、B4 分别抽查 3 个真实 Decode 输入，6 次在原始历史上调用相同的 `view` 均失败。仅为验证，在独立紧排副本上运行未修改的 TileOPs 更新算子，6/6 的活跃槽历史与 vLLM 逐元素一致。卷积输出相对 vLLM 的相对 L2 为 0.002095 至 0.003009，未评估吐词影响。副本上的结果不会写回原池，不能直接用于在线接入。

本次纯预填充融合了卷积和后处理，直接产出 q、k、v、g、beta，未调用独立 `causal_conv1d_fn`。保留原生融合路径。若只替换 Decode，卷积更新必须继续使用融合预填充留下的同一个池。对整段的回退应在卷积前决定，若已经更新卷积，后续回退只能复用卷积结果。

建议将 D02 作为卷积算子的布局兼容性候选，保留 `conv_state_indices`，由更新内核按实际槽、通道、时间步长直接读写，同时支持 x 的行步长。单独在插件处理填充语义，[vLLM 卷积跳过 0](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/ops/causal_conv1d.py#L825-L834)，TileOPs 用 -1 跳过，0 可用。这里的实测不含填充、推测解码及混合批次，未测性能。
