# 两条路径如何共用同一套适配器

算子路径保留模型前向的调用顺序。模型路径在 27B 的 MLP 内合并投影与激活，省去两次调用之间的中间结果传递。原有投影层、权重名及加载器保持不变。

```mermaid
flowchart TD
  A["vLLM 加载 General Plugin"] --> B["注册 OOT 类与 CUSTOM Attention Backend"]
  B --> C{"LLM 是否指定模型覆盖"}
  C -->|否| D["vLLM 内置 27B"]
  C -->|是| E["ModelRegistry → 27B 子类"]
  E --> F["复用原解码层，替换其中的 MLP"]
  D --> G["原 MLP 前向"]
  F --> H{"输入 ≥ 2048 行且满足融合条件"}
  H -->|否| G
  H -->|是| I["TileOPs GEMMFwdOp<br/>Gate/Up + SiLU 乘法"]
  G --> J["沿用原 Down 投影"]
  I --> J
  D -. 复用 .-> K["通用适配器<br/>Embedding、Linear、GDN、GQA"]
  F -. 复用 .-> K
```

## 1. 接入现有算子

[pyproject.toml](../pyproject.toml) 声明一个 [General Plugin](https://docs.vllm.ai/en/v0.35.0/design/plugin_system/)。vLLM 发现并调用 [register()](../tileops_vllm/__init__.py)，在模型进程导入 [adapters](../tileops_vllm/adapters/__init__.py)，执行各模块的注册装饰器。普通 Python 导入不会主动注册。

```toml
[project.entry-points."vllm.general_plugins"]
tileops = "tileops_vllm:register"
```

| 接口 | 注册示例 | 本分支替换范围 |
|---|---|---|
| [CustomOp OOT](https://docs.vllm.ai/en/v0.35.0/design/custom_op/#register-a-new-customop-in-oot-device-plugins) | [`@ChunkGatedDeltaRule.register_oot`](../tileops_vllm/adapters/gdn.py) | GDN 预填充。当前接受 2 至 1024 行，超出后走原实现 |
| [PluggableLayer OOT](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/custom_op.py) | [`@MergedColumnParallelLinear.register_oot`](../tileops_vllm/adapters/linear.py) | 包装未量化投影的乘法方法。其他层入口处理 LM Head、词表、GDN 解码和卷积历史 |
| [Attention Backend](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/registry.py) | [`register_backend(AttentionBackendEnum.CUSTOM, …)`](../tileops_vllm/__init__.py) | 沿用 FlashAttention 的 KV 写入，按 vLLM 的原页表读取分页 GQA |

[生成脚本](../examples/qwen27/generate.py)给两条路径传入相同配置。注册决定哪些入口可用，实例配置与输入检查决定本次调用是否启用。条件不满足时执行原实现，涉及状态更新的整段回退在写入前决定。

```python
attention_config={"backend": "CUSTOM"},
additional_config={"tileops_profile": "qwen27-text", "gdn_prefill_backend": "triton"},
```

显式选择 `CUSTOM` 保留了 `FLASH_ATTN` 原生对照。设备分派由 TileOPs 内部完成，适配包不接管 Platform 或 Worker，也不全局覆盖 ATen。

## 2. 只为 27B 改写 MLP

加上 `--model-plugin` 后，传给 `LLM` 的参数只多一项。

```python
from tileops_vllm.models import qwen27_overrides

options = {"model_class_overrides": qwen27_overrides()}
```

[映射函数](../tileops_vllm/models/__init__.py)保留 checkpoint 中的架构名 `Qwen3_5ForConditionalGeneration`。vLLM 0.35.0 的 [model_class_overrides](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/model.py#L1250-L1278) 在引擎和 Worker 中调用 [ModelRegistry.register_model](https://docs.vllm.ai/en/v0.35.0/contributing/model/registration/#out-of-tree-models)。该接口用于开发验证，同名架构的覆盖在进程内有效。

[模型子类](../tileops_vllm/models/qwen3_8/model.py)先调用原构造函数，再将符合条件的 MLP 换成 [TileQwen27MLP](../tileops_vllm/models/qwen3_8/layers.py)。它直接复用 Gate/Up 权重，按实际传入的行数决定是否调用 `GEMMFwdOp(trans_b=True, activation="silu_and_mul")`。原 Down 投影仍可命中通用适配器。未满足条件时调用父类的 `forward`，其中的 OOT 适配继续生效。

## 3. 何时考虑 Fusion Pass

**本示例走显式模型融合。** vLLM 0.35.0 的 [NVIDIA 模型](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen3_5/__init__.py#L3-L25)使用 Eager 和可分段 CUDA Graph。本例关闭 `torch.compile`，解码图只回放已捕获的操作，预填充 MLP 不经过 Inductor Pass。

**各后端可以选择图融合。** 若编译阶段的 FX 图中能稳定识别投影、拆分、SiLU 和乘法，后端可通过 [inductor_passes](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/compilation.py#L742-L747) 注册匹配和替换规则。PyTorch 注册使 TileOPs 调用能进入图，具体融合范围和形状阈值由后端决定。模型子类与局部 Pass 也可组合使用。

**仓库规划。** 通用算子替换适配计划迁入 TileOPs 主仓。各硬件后端维护自己的 FX 图改写、模型级适配、融合内核和性能验证。NVIDIA（NV）后端由 TileOPs 主仓直接维护，其他后端由相应的后端仓库维护。主仓可提供通用的算子语义查询接口，融合策略由后端决定。

[完整方案与迁移计划](https://github.com/superAngGao/tileops-vllm/blob/experiment/flash-next-model/ops/INTEGRATION.md#plan) · [FX 图替换实验](https://github.com/superAngGao/tileops-vllm/blob/experiment/flash-next-model/ops/INTEGRATION_REFERENCE.md#fx)
