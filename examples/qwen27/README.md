# Qwen3.8-27B 算子级接入

本例使用 vLLM 内置模型和原始权重。安装包声明一个 General Plugin，加载时注册 13 个 OOT 类和一个独立的注意力后端。模型仍由 vLLM 构造，TileOPs 负责算子计算。没有自定义模型、Platform、Worker 或 ATen 覆盖。

## 安装与调用

在已有 vLLM 0.35.0 和兼容 TileOPs 的独立环境中，从仓库根目录执行。示例使用单张 H200、BF16、TP1、PP1、纯文本输入和解码 CUDA Graph。

```bash
python -m pip install --no-deps --no-build-isolation .
python examples/qwen27/generate.py /path/to/Qwen3.8-27B "请用一句话解释 KV Cache 的作用。"
```

已测试环境为 Python 3.12、PyTorch 2.14.0+cu132 和 TileLang 0.1.16。安装包仅包含适配器。完整 GDN 路径依赖支持 FP32 门、设备端序列偏移、带槽距状态池和卷积历史更新的 TileOPs 实验构建。普通发布版的实际覆盖可能较少。分页 GQA 需要支持交错 KV 直接读取的版本。

[调用代码](generate.py) 只使用 vLLM API。两个配置分别控制算子范围和注意力后端。

```python
additional_config={"tileops_profile": "qwen27-text", "gdn_prefill_backend": "triton"},
attention_config={"backend": "CUSTOM"},
```

vLLM 自动发现包，无需手动调用 `register()`、`select()` 或设置 `TILEOPS=1`。请确保其他插件没有占用 `CUSTOM`。未指定配置时，默认仅对合格的 MLP 投影启用 TileOPs。

## 对照设计阅读代码

从 [pyproject.toml](../../pyproject.toml) 的 `vllm.general_plugins` 进入 [register()](../../tileops_vllm/__init__.py)。它在模型构造前加载 [OOT 适配模块](../../tileops_vllm/adapters/__init__.py)，并在 `CUSTOM` 空闲时注册分页注意力后端。[compat.py](../../tileops_vllm/compat.py) 限定已验证环境，[runtime.py](../../tileops_vllm/runtime.py) 读取每个实例的配置。

| 官方接口 | vLLM 调用点 | 适配实现 |
|---|---|---|
| CustomOp OOT | ChunkGatedDeltaRule | [GDN 预填充](../../tileops_vllm/adapters/gdn.py#L26) 调用 GDNFwdOp 并返回末状态 |
| CustomOp OOT | SiluAndMul、RMSNormGated、GemmaRMSNorm | [激活](../../tileops_vllm/adapters/activation.py)与[归一化](../../tileops_vllm/adapters/norm.py)按输入与配置选择。27B 主干绕过 GemmaRMSNorm |
| CustomOp OOT | Conv3dLayer、ApplyRotaryEmb、MMEncoderAttention | [视觉适配](../../tileops_vllm/adapters/vision.py)用于图像分块、旋转和非因果注意力，纯文本运行不调用 |
| PluggableLayer OOT | VocabParallelEmbedding | [词表查询](../../tileops_vllm/adapters/embedding.py)复用原始权重和 int32 词元编号 |
| PluggableLayer OOT | MergedColumnParallelLinear、QKVParallelLinear、RowParallelLinear、ParallelLMHead | [线性层](../../tileops_vllm/adapters/linear.py)只包装未量化矩阵乘法，保留权重加载与并行逻辑 |
| PluggableLayer OOT | QwenGatedDeltaNetAttention | [GDN 解码](../../tileops_vllm/adapters/gdn.py#L190)按 vLLM 提供的槽号更新卷积历史和递推状态。门控归一化通过层内回调接入 |
| Attention Backend | AttentionBackendEnum.CUSTOM | [TileAttention](../../tileops_vllm/adapters/attention.py)复用 FlashAttention 的 KV 写入。TileOPs 按原页表读取，vLLM 继续管理缓存 |

## 启用范围

注册数量与命中位置分别统计。一个线性层注册可以覆盖多处投影。形状、精度或状态布局不满足要求时，适配器在写入前选择原生路径。

- `qwen27-text` 选用 12 个文本计算位置，包含 Embedding、MLP 和注意力投影、GDN 预填充及解码、卷积更新、分页 GQA、LM Head。
- `qwen27` 供隔离实验使用，额外开放 BA 投影、SiLU 和 GDN 门控归一化等。此前全开时 8 条对话中有 1 条与基线分歧。视觉接入需要另行启用图像输入。
- 保留原生的部分包括主干归一化、融合 QK Norm 与 RoPE、预填充和混批卷积、KV 写入、Min-P 及 Top-K/Top-P 采样。

详见[接入设计](../../ops/INTEGRATION.md)和[逐项验证记录](../../ops/QWEN_REVIEW.md)。如需比较同一模型的两条路径，请另装 [NV 包](https://github.com/superAngGao/tileops-vllm/blob/backend/nvidia/examples/qwen27/README.md)，按相同调度参数比较融合命中和输出。
