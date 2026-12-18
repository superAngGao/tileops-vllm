# GDN 接入复核清单

用于讨论，尚未公开提单。对照 [TileOPs 97dff3e4d](https://github.com/tile-ai/TileOPs/tree/97dff3e4d/src/tileops) 和 [vLLM 0.35.0 的单步递推](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py#L295-L341)。[完整算子表](README.md) · [历史测量口径](LAYOUT.md) · [逐次记录](../bench/layout_audit.json)

| 项目 | 旧插件 B1 / B4 每层 µs | 问题归属和下一步 |
|---|---:|---|
| D01.1 状态池槽距，已记录 | 11.36 / 30.50 | 主仓性能候选。旧插件为活跃槽提取、掩码、散写。主仓直接收带填充的池时还有整池复制与回写，二者不可叠加。优先处理单步、非推测、按槽更新的 GDN Decode |
| D01.2 五个输入视图，待讨论 | 0 / 9.40 | 主仓性能候选。卷积结果和门投影的切片在 decode 入口被打包。保留现有参数，先支持行内紧排、行间有间隔的视图 |
| D01.3 填充判断及输出掩码 | 4.52 / 5.27 | 先查插件。vLLM 的 packed decode 在槽号 ≤0 时输出零并跳过更新，TileOPs 允许有效槽 0，-1 跳过但不保证输出零。只在适配边界转换，不能全局改 0 的语义。核对图补齐、批内无效槽和尾部无效行的区别 |
| D01.4 输出缓冲，留到最后 | 0.95 / 1.06 | 插件最后一次写到 `core_attn_out`。主仓有标准 `buffer: out` 机制，GDN 多分支契约最后讨论。不能将掩码开销全算在复制上 |
| D01.5 类型转换 | 1.47 / 1.48 | 插件对 `A_log`、`dt_bias` 调用 `.float()`。[规格](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/manifest/spec/linear_attention.yaml#L101-L116) 要求 FP32。已核实只有 `dt_bias` 从 BF16 转为 FP32。建议插件在加载后准备一次，重载后刷新 |
| C26 预填充 | 另测 | [接入处](../tileops_vllm/adapters.py#L137-L161) 将 FP32 门降至 BF16。旧 eager 8 条有 1 条分歧，尚不能归因。固定输入比较原生、原生加门舍入、TileOPs 相同舍入与 FP32 门候选，检查末态和后续解码。vLLM 在该入口外管理批内状态 |
| D02 卷积 | 未计入 | 保留原生。确认实际槽距、通道步长、槽号及更新次数后再评估替换。任何整段回退必须在卷积写入前决定 |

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

B4 下 q/k/v 行距均为 10240，实际行宽为 2048/2048/6144。两门行距为 96，行宽各 48。B1 只有一行，即使行距很大也可能已满足连续判定。其他模型的门投影行距可以不同。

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
