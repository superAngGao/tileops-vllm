# GDN 接入复核清单

用于讨论，尚未公开提单。对照 [TileOPs 97dff3e4d](https://github.com/tile-ai/TileOPs/tree/97dff3e4d/src/tileops) 和 [vLLM 0.35.0 的单步递推](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py#L295-L341)。[完整算子表](README.md) · [历史测量口径](LAYOUT.md) · [逐次记录](../bench/layout_audit.json)

| 项目 | 旧插件 B1 / B4 每层 µs | 问题归属和下一步 |
|---|---:|---|
| D01.1 状态池槽距，已记录 | 11.36 / 30.50 | 主仓性能候选。旧插件为活跃槽提取、掩码、散写。主仓直接收带填充的池时还有整池复制与回写，二者不可叠加。优先处理单步、非推测、按槽更新的 GDN Decode |
| D01.2 五个输入视图，待讨论 | 0 / 9.40 | 主仓性能候选。卷积结果和门投影的切片在 decode 入口被打包。保留现有参数，先支持行内紧排、行间有间隔的视图 |
| D01.3 填充判断及输出掩码 | 4.52 / 5.27 | 先查插件。vLLM 的 packed decode 在槽号 ≤0 时输出零并跳过更新，TileOPs 允许有效槽 0，-1 跳过但不保证输出零。只在适配边界转换，不能全局改 0 的语义。核对图补齐、批内无效槽和尾部无效行的区别 |
| D01.4 输出缓冲 | 0.95 / 1.06 | 插件最后一次写到 `core_attn_out`。核实是否有可复用的输出接口，再决定是否申请可选 `out`。不能将掩码开销全算在复制上 |
| D01.5 类型转换 | 1.47 / 1.48 | 插件对 `A_log`、`dt_bias` 调用 `.float()`。[规格](https://github.com/tile-ai/TileOPs/blob/97dff3e4d/src/tileops/manifest/spec/linear_attention.yaml#L101-L116) 要求 FP32。记录实参 dtype 后才能定位那一次转换。静态参数可考虑加载后准备并随重载刷新 |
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
