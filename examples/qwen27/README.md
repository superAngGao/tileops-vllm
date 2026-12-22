# Qwen3.8-27B 接入

默认使用 vLLM 内置模型和原始权重。安装包声明一个 General Plugin，加载时注册 13 个 OOT 类和一个独立的注意力后端。模型仍由 vLLM 构造，TileOPs 负责算子计算。默认保留内置模型，按需启用下文的模型插件。

## 安装与调用

在已有 vLLM 0.35.0 和兼容 TileOPs 的独立环境中，从仓库根目录执行。示例使用单张 H200、BF16、TP1、PP1、纯文本输入和解码 CUDA Graph。

```bash
python -m pip install --no-deps --no-build-isolation .
python examples/qwen27/generate.py /path/to/Qwen3.8-27B "请用一句话解释 KV Cache 的作用。"
```

已测试环境为 Python 3.12、PyTorch 2.14.0+cu132 和 TileLang 0.1.16。安装包包含适配器和可选模型实现。完整 GDN 路径依赖支持 FP32 门、设备端序列偏移、带槽距状态池和卷积历史更新的 TileOPs 实验构建。普通发布版的实际覆盖可能较少。分页 GQA 需要支持交错 KV 直接读取的版本。

[调用代码](generate.py) 默认使用 vLLM 内置模型。两个配置分别控制算子范围和注意力后端。

```python
additional_config={"tileops_profile": "qwen27-text", "gdn_prefill_backend": "triton"},
attention_config={"backend": "CUSTOM"},
```

vLLM 自动发现包，无需手动调用 `register()`、`select()` 或设置 `TILEOPS=1`。请确保其他插件没有占用 `CUSTOM`。未指定配置时，默认仅对合格的 MLP 投影启用 TileOPs。

## 可选的模型级融合

```bash
python examples/qwen27/generate.py /path/to/Qwen3.8-27B --model-plugin "$(cat long_prompt.txt)"
```

[模型入口](../../tileops_vllm/models/__init__.py)向 vLLM 0.35.0 的 `LLM` 传入 `model_class_overrides=qwen27_overrides()`。这个开发接口会在进程内注册同名架构 `Qwen3_5ForConditionalGeneration`，请在不同进程运行基线和插件。权重目录和模型配置保持原样。

[模型子类](../../tileops_vllm/models/qwen3_8/model.py)复用原有 64 层中的各个投影及其权重加载器。[MLP](../../tileops_vllm/models/qwen3_8/layers.py) 在合格输入上直接调用 `GEMMFwdOp(trans_b=True, activation="silu_and_mul")`，然后调用原有 Down 投影。按每次调度实际传给 MLP 的行数判断，至少 2048 行才尝试融合。示例允许每步调度 4096 个 token。短提示也能生成文本，但不会触发这项融合。可用 `llm.collective_rpc("get_model_inspection")` 核对 `tile27_layers` 和 `tile27_calls`，预热也会计数。

请求调度、分块预填充、KV Cache 和 GDN 状态管理沿用 vLLM。解码继续用 `FULL_DECODE_ONLY`。PDL 取决于具体 CUDA 内核及其启动方式，模型注册本身不保证 PDL。

### 三组对照

在同一张 H200 上依次启动三个独立进程。使用完整权重，关闭前缀缓存，分别输入 512、2048、4096 个 token。每个长度默认运行 5 次，每次贪心生成 128 个 token。脚本会检查模型类和融合调用次数，记录输入摘要、输出 token ID、预填充和解码耗时。按 `n`、`seed` 和 `prompt_hash` 对齐结果，比较 `ids`。对比 `oot` 和 `model` 可以单独看 MLP 改动的影响。

```bash
for mode in native oot model; do
    python bench/qwen27_model.py "$mode" "$mode.jsonl" --model /path/to/Qwen3.8-27B
done
```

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

详见[接入设计](../../ops/INTEGRATION.md)和[逐项验证记录](../../ops/QWEN_REVIEW.md)。Flash-Next 的模型专属融合未包含在本包中。
