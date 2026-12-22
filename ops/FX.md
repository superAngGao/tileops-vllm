# FX 图替换实验 · 27B MLP

### 谁决定融合

[PyTorch 注册](https://github.com/tile-ai/TileOPs/blob/af38f89fd1485823a3ed8a82982faea91ac47c92/docs/design/ops-design.md#compile-dispatch-boundary)让编译器能在 FX 图中表示 TileOPs 调用。vLLM 的 OOT 注册负责把已有组件的调用转给适配器。二者都不会自动生成融合规则。

后端可通过 [inductor_passes](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/compilation.py#L742-L747) 向 [vLLM 编译流程](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/compilation/backends.py#L940-L958) 提交 Pass。例如，在同一张图中匹配投影、拆分、SiLU 和乘法，检查权重顺序、精度和中间结果的其他使用者，再用下面的函数生成替换子图。

```python
from tileops.gemm import GEMMFwdOp

gate_up = GEMMFwdOp(trans_b=True, activation="silu_and_mul")

def replacement(x, weight):
    return gate_up(x, weight)
```

### FX 实验验证了什么

在 TileOPs `af38f89fd` 和 PyTorch 2.14 上，用 [make_fx](https://docs.pytorch.org/docs/main/generated/torch.fx.experimental.proxy_tensor.make_fx.html) 追踪上述函数，再用 [replace_pattern](https://docs.pytorch.org/docs/main/fx.html#subgraph-rewriting-with-replace-pattern) 改写最小子图。输入为 BF16，权重形状为 [34816, 5120]。下表记录 Fake Tensor 和 Meta Tensor 的结果。

| 检查项 | 观测结果 |
|---|---|
| 子图替换 | 输入 2048、4096 行时各命中一次，均得到单个 TileOPs 节点，输出宽度为 17408。 |
| 维度与布局 | 从 `node.meta["val"]` 可读形状、步长和类型。符号追踪保留输出宽度 N // 2。 |
| 算子语义 | 普通与融合 GEMM 的目标都为 `tileops.gemm_fwd.default`，只看名称无法判断激活配置。 |
| 实例生命周期 | 释放最后一个强引用后，执行图会报错。持有 Op 实例可保持调用有效。 |

动态行数 M 在编译时可能未知。如果无法证明 M ≥ 2048，后端可以保留原图，或让替换算子在运行时选择路径。以上实验仅验证图结构与元数据，尚未验证 vLLM 中的 Pass 命中、GPU 数值或性能。

### 接口建议

[TileOPs 编译边界](https://github.com/tile-ai/TileOPs/blob/af38f89fd1485823a3ed8a82982faea91ac47c92/src/tileops/_ops/compile_boundary.py#L48-L91)以弱引用保存 Op 实例。按公开 Op 追踪替换函数时，调用方应当在图的有效期内保留实例。查询已有节点时，仅看目标名称无法区分普通 GEMM 和融合 GEMM。建议主仓提供只读的节点识别和算子配置查询接口，由各后端据此决定是否改写子图。该接口尚未实现。维度、步长和类型可直接读取 FX 元数据。元数据缺失时，实验中用 `FakeTensorProp` 成功恢复了输出形状。
