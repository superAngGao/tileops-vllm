# E01 · Qwen3.8-27B 输入词表查找

**结论**　TileOPs 现有 `EmbeddingFwdOp` 可以直接接入。H200 上查表耗时下降，整模型吞吐未稳定通过无回退检查，保留显式启用。默认仍为 `gemm`。

## 接入范围

在 [安装与运行示例](../README.md#environment-and-installation) 中，把创建 LLM 之前的选择改为 `select("embedding")`。单进程实验需要在导入 vLLM 前设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0`。这一轮只开启 E01。

[TileVocabEmbedding](../tileops_vllm/adapters/embedding.py) 通过 `VocabParallelEmbedding.register_oot` 接入，在 vLLM 转换索引类型之前传入原始 int32 ID。每次读取当前权重的共享存储视图，只缓存 Op 实例。权重加载、词表管理和输出投影仍由 vLLM 负责。

- 已验证 Qwen3.8-27B 纯文本、TP1、PP1、BF16、未量化、无 LoRA 和推测解码。输入为一维连续 CUDA int32，词表为同设备连续 BF16，形状为 `[248320, 5120]`。
- 未选择、配置或张量条件不满足、启用梯度时调用父类。依赖 vLLM 提供合法词表 ID，图捕获时不做同步范围检查。未验证外部任意 ID、混合模态和分布式推理。

## H200 验证

vLLM 0.35.0，PyTorch 2.14.0+cu132，TileLang 0.1.16，TileOPs [92e532a](https://github.com/tile-ai/TileOPs/commit/92e532a891e5df870cb5b29765bf578951c72b88)。[测量记录](embedding-validation.json) 保留每次吞吐计时、命中情况和 CUPTI 汇总。

三组对照中，每组 8 个对话共 126 个生成 token 全部一致，所选 token 的 logprob 最大绝对差为 0。预填充抽样输出及 Eager 单 token 抽样输出逐元素相同。B1、B4 各请求生成 32 个 token，输出与原生一致。CUDA Graph 覆盖 B1 至 B4，B1 和 B4 各核对了 31 次解码回放。

### 解码图中的查表

同卡 CUPTI 采样 5 次回放，表中为中位数。原生路径先将 ID 转为 int64，再执行 `indexSelectSmallIndex`。接入后只执行一个 `embedding_kernel`，紧接首层归一化，整图内核数从 900 降至 899。

| 批量 | 原生查表 μs | E01 查表 μs | 耗时下降 | 原生整图 ms | E01 整图 ms |
|---|---:|---:|---:|---:|---:|
| B1 | 3.487 | 1.600 | 54.1% | 14.124 | 14.117 |
| B4 | 5.504 | 1.728 | 68.6% | 14.785 | 14.791 |

每次前向只查表一次。按整图时长折算，直接节省约 0.013% 和 0.026%，容易被运行波动淹没。

### 完整生成吞吐

每组由同一张卡分别运行原生和插件进程。两组 CUDA Graph 交错运行，每项 15 次。Eager 一组，每项 5 次。按生成 token 总数除以耗时中位数计算 tokens/s。

| 执行方式 | B1 原生 | B1 E01 | B1 变化 | B4 原生 | B4 E01 | B4 变化 |
|---|---:|---:|---:|---:|---:|---:|
| CUDA Graph ① | 63.55 | 62.65 | −1.4% | 244.56 | 241.41 | −1.3% |
| CUDA Graph ② | 58.28 | 58.32 | +0.1% | 221.80 | 241.35 | +8.8% |
| Eager | 40.51 | 38.10 | −5.9% | 161.35 | 152.17 | −5.7% |

第二组 B4 原生基线明显偏低。现有数据不足以将吞吐变化归因于查表。Eager 仍需交错复测并拆分主机分派和设备耗时。

## 复测

在仓库根目录按 [README](../README.md#reproduce-the-comparison) 准备环境变量，使用上述 TileOPs 版本。基线容器不安装插件。

```bash
bash bench/container.sh results/native native --graph --repeat 15
bash bench/container.sh results/e01 embedding --graph --repeat 15
python -m bench.paired results/native/native.json results/e01/embedding.json --strict
bash bench/container.sh results/native-eager native --repeat 5
bash bench/container.sh results/e01-eager embedding --repeat 5
python bench/compare.py results/native-eager/native.json results/e01-eager/embedding.json
```

在已准备好的原生与插件环境中分别运行 `python bench/profile_graph.py "$MODEL" trace-native native` 和 `python bench/profile_graph.py "$MODEL" trace-e01 embedding`，再运行 `python bench/profile_summary.py trace-native trace-e01 --embedding` 检查查表位置、拷贝与内核数。
