# 运行与验证 Qwen3.8-27B

[两条路径的结构](../../ops/INTEGRATION.md) · [生成脚本](generate.py) · [对照脚本](../../bench/qwen27_model.py)

## 运行条件

按[仓库首页](../../README.md)安装。验证使用 vLLM 0.35.0、PyTorch 2.14.0+cu132、TileLang 0.1.16 和支持下列接口的 TileOPs 实验构建。运行前确认 `import tileops` 可用，vLLM 允许加载 `tileops` 插件，且 `CUSTOM` 未被其他插件占用。

- 单张 H200，BF16，TP1 / PP1，纯文本，关闭 LoRA、推测解码和前缀缓存。
- TileOPs 需提供支持交错 KV 的 `GQAPagedFwdOp`，模型路径还需 `GEMMFwdOp(activation="silu_and_mul")`。
- GDN 预填充依赖 FP32 门值和设备端序列偏移。单步解码依赖带槽距的状态池，卷积更新依赖 `round_products`。适配器会检查这些能力，缺失时相应计算回退。普通发布版的覆盖可能不同。

vLLM 自动发现安装包。无需 `TILEOPS=1` 或手动调用注册函数。生成脚本对两条路径都设置 `tileops_profile="qwen27-text"` 和 `attention_config={"backend": "CUSTOM"}`。未设置该 profile 时，本分支的通用适配器沿用原实现。

<a id="check"></a>

## 检查两条路径

从仓库根目录分别执行。每次使用新的结果文件名。

```bash
MODEL=/path/to/Qwen3.8-27B
python bench/qwen27_model.py oot oot.jsonl --model "$MODEL" --repeats 1
python bench/qwen27_model.py model model.jsonl --model "$MODEL" --repeats 1
```

脚本使用精确的输入 token 数，先预热，再贪心生成 128 个 token。B1 下每次最多调度 4096 个 token，模型路径应满足以下检查。

| 输入 token | MLP 路径 | 每次请求新增的融合分支调用 |
|---:|---|---:|
| 512 | 沿用普通前向 | 0 |
| 2048 | Gate/Up 与激活合并 | 64 |
| 4096 | Gate/Up 与激活合并 | 64 |

脚本通过 `get_model_inspection` 检查模型类和计数。一次重复的 `AFTER - BEFORE` 应为 128。计数反映进入模型分支的次数，底层实际内核需用 profiler 确认。运行时以单次 MLP 输入行数判断，长请求分块后也可能走普通前向。

## 与原生 vLLM 对照

```bash
for mode in native oot model; do
    python bench/qwen27_model.py "$mode" "run-$mode.jsonl" --model "$MODEL" --repeats 5
done
```

原生组禁用插件并指定 `FLASH_ATTN`。三组使用 `FULL_DECODE_ONLY`，预填充为 Eager。按 `n`、`seed`、`prompt_hash` 对齐请求后比较 `ids`。对比 `oot` 和 `model` 衡量模型融合的增量。

- `ttft_ms` 为首 token 延迟，`prefill_ms` 从引擎调度计至首 token，包含首 token 生成。
- `decode_tps` 用后续 127 个 token 除以首尾 token 间隔。该指标包含引擎调度。脚本未逐次统计图回放。
- 首次遇到某些形状时会触发 TileLang 编译。预热耗时单列，计时结果不含预热。

## 验证结果与已知差异

本分支的安装包通过 20 项测试。在同一张共享 H200 上，算子和模型路径各运行 512、2048、4096 token 三条输入，均完成 B1 解码图捕获。6 条请求各生成 128 个 token，与整理前各自路径的同一输入逐 token 一致。模型融合分支在计时阶段共调用 128 次。

[整理前的实现](https://github.com/superAngGao/tileops-vllm/commit/9eb103a)在共享 H200 上各测了 15 条请求。与原生逐 token 一致的请求数为算子路径 10 条、模型路径 13 条。分歧集中在长输入。该历史结果用于说明验证范围，不能作为本分支的精度保证。
