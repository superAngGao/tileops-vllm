# Qwen3.8-27B 模型级融合

按照[安装说明](../../README.md#从源码安装)安装通用包和 NV 包，从 NV 分支根目录运行。要求单张 H200、BF16、TP1、PP1、纯文本输入。完整 GDN 路径依赖兼容的 TileOPs 实验构建，见[算子级要求](https://github.com/superAngGao/tileops-vllm/blob/integration/operators/examples/qwen27/README.md)。

```bash
python examples/qwen27/generate.py /path/to/Qwen3.8-27B
python examples/qwen27/generate.py /path/to/Qwen3.8-27B "$(cat long_prompt.txt)" --model-plugin
```

两组都启用 `qwen27-text` 和 `CUSTOM`。仅第二组传入模型映射。

[模型入口](../../tileops_vllm_nv/models/__init__.py)向 vLLM 0.35.0 的 `LLM` 传入 `model_class_overrides=qwen27_overrides()`。这个开发接口会在进程内注册同名架构 `Qwen3_5ForConditionalGeneration`，请在不同进程运行基线和插件。权重目录和模型配置保持原样。

[模型子类](../../tileops_vllm_nv/models/qwen3_8/model.py)复用原有 64 层中的各个投影及其权重加载器。[MLP](../../tileops_vllm_nv/models/qwen3_8/layers.py) 在合格输入上直接调用 `GEMMFwdOp(trans_b=True, activation="silu_and_mul")`，然后调用原有 Down 投影。按每次调度实际传给 MLP 的行数判断，至少 2048 行才尝试融合。示例允许每步调度 4096 个 token。短提示也能生成文本，但不会触发这项融合。可用 `llm.collective_rpc("get_model_inspection")` 核对 `tile27_layers` 和 `tile27_calls`，预热也会计数。

请求调度、分块预填充、KV Cache 和 GDN 状态管理沿用 vLLM。解码继续用 `FULL_DECODE_ONLY`。PDL 取决于具体 CUDA 内核及其启动方式，模型注册本身不保证 PDL。

### 三组对照

在同一张 H200 上依次启动三个独立进程。使用完整权重，关闭前缀缓存，分别输入 512、2048、4096 个 token。每个长度默认运行 5 次，每次贪心生成 128 个 token。脚本会检查模型类和融合调用次数，记录输入摘要、输出 token ID、预填充和解码耗时。按 `n`、`seed` 和 `prompt_hash` 对齐结果，比较 `ids`。对比 `oot` 和 `model` 可以单独看 MLP 改动的影响。

```bash
for mode in native oot model; do
    python bench/qwen27_model.py "$mode" "$mode.jsonl" --model /path/to/Qwen3.8-27B
done
```

## 分包回归检查

2026-12-22 在同一张 H200 上依次运行 `oot` 和 `model`，vLLM 0.35.0、BF16、TP1、`FULL_DECODE_ONLY`，每种长度使用 `--repeats 1`，贪心生成 128 个 token。先单独安装通用包，再加装 NV 包。两组都以输入摘要、种子和长度对齐[拆分前的运行脚本](https://github.com/superAngGao/tileops-vllm/blob/965c6dba5f5a2d343c1a52c3510a372f8ab97413/bench/qwen27_model.py)所生成的历史记录。

| 输入 token | 算子路径与拆分前一致 | 模型路径与拆分前一致 | 模型路径预热时单请求融合次数 |
|---|---|---|---|
| 512 | 是 | 是 | 0 |
| 2048 | 是 | 是 | 64 |
| 4096 | 是 | 是 | 64 |

正式计时的三次请求合计新增 128 次融合。与历史原生记录相比，算子路径的 4096 输入仍有分歧，其余五条结果逐 token 一致。此轮只检查分包回归和融合命中，样本不足以判断性能变化或整体数值一致性。
