# Qwen3.8-27B 视觉编码器走查

**插件验证**　通过 `select("patch", "rotary", "vision")` 单独启用视觉路径，语言模型使用原生计算。H200 上三组图文请求生成 18 个 token，与独立原生进程逐个一致，最大 logprob 绝对差 0.148。每组调用 1 次投影、27 次旋转和 27 次非因果注意力。每组首个投影和旋转样本与原生相同，注意力首层相对 L2 误差 0.00087–0.00115。保留原始图像边界，未测视频、整塔捕图或首 token 延迟。

复测用 [bench/vision.py](../bench/vision.py)。以下为早期独立算子走查。

## 从图像到语言模型

vLLM 0.35.0，TileOPs [92e532a8](https://github.com/tile-ai/TileOPs/tree/92e532a891e5df870cb5b29765bf578951c72b88)，H200，PyTorch 2.14.0+cu132，BF16，TP1，关闭前缀缓存，启用视觉塔。原生 Eager 引擎用三组程序生成的彩色测试图做贪心生成，每组生成 6 个 token。每个请求触发一次分块投影和 27 次视觉注意力，之后解码没有重复触发视觉塔。

| 输入图像尺寸（高 × 宽） | 实际 patch 数 | 编码器序列边界 | 合并后视觉 token 数 |
|---|---:|---|---:|
| 256 × 256 | 256 | [0, 256] | 64 |
| 128 × 256 与 256 × 256 | 544 | [0, 288, 544] | 136 |
| 512 × 512 | 1024 | [0, 1024] | 256 |

预处理会调整图像尺寸。应使用实际偏移张量，不能由原图尺寸推断双图的分界。[视觉塔](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/qwen3_vl.py#L871-L915) 先投影并加位置嵌入，再运行 27 层注意力与 MLP。最后每 2 × 2 个空间 patch 合并，输出宽度 5120，交给语言模型。以下 T 指合并前的 patch 总数。

## C17 · Conv3dLayer

[分块投影](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/qwen3_vl.py#L388-L415) 的输入为 `[T,3,2,16,16]`。核与步长均为 `(2,16,16)`，无填充、单组，每个 patch 只产生一个空间位置。实测 [Conv3dLayer.forward_cuda](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/conv.py#L158-L210) 的 `enable_linear=True`，走 `_forward_mulmat`。

三组输入上，原生重放、TileOPs 带偏置 GEMM 和通用 Conv3d 都与记录的原生投影输出逐元素一致。独立 CUDA Graph 耗时如下，单位 μs。

| T | vLLM 线性投影 | GEMMFwdOp 含偏置 | Conv3dFwdOp |
|---:|---:|---:|---:|
| 256 | 5.160 | 5.014 | 262.302 |
| 544 | 6.521 | 6.622 | 555.363 |
| 1024 | 8.342 | 8.696 | 1034.055 |

插件使用 `Conv3dLayer.register_oot`，仅在该布局用视图取 `X[T,1536]` 和 `W[1152,1536]`，调用 `GEMMFwdOp(trans_b=True)(X,W,bias)`，返回 `[T,1152,1,1,1]`。现有文本线性层适配不覆盖这里的直接函数调用和偏置。仅 256 个 patch 的 GEMM 略快，暂无稳定替换收益。此次结论仅适用于该投影形状。

## C27 · MMEncoderAttention

[视觉 QKV 投影](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/qwen2_5_vl.py#L384-L424) 后，vLLM 已经对 Q/K 做旋转位置编码。实际 [MMEncoderAttention.forward_cuda](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/attention/mm_encoder_attention.py#L820-L846) 选中 FlashAttention，重放版本为 FA3。Q、K、V 均为 16 头，头维 72，是等头数、非因果、无 KV 缓存的自注意力。

- **插件入口**　可用 `MMEncoderAttention.register_oot`。把 `[1,T,16,72]` 视为 `[T,16,72]`，同一个 int32 偏移张量传给 Q 和 KV。使用 `is_causal=False` 和原缩放系数，不再做 RoPE。恢复原始四维形状。不能直接套用文本分页后端。未验证的特殊掩码、FP8、其他后端元数据和编码器图填充先回退。
- **算子边界**　Q/K 的 token 步长为 1152，V 仍是 QKV 的切片，步长为 3456。[现有 Varlen Op](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/src/tileops/_ops/attention/gqa/varlen.py#L191-L206) 对输入做连续化。若要取消 V 拷贝，需同时让所选内核支持实际步长，保留连续路径和不支持布局的回退。插件不额外复制 V。

### 第一层的独立 CUDA Graph 重放

| T | FA3 μs | TileOPs 含整理 μs | 加速比 | 预先整理 V 后 μs | 每层 V 副本 |
|---:|---:|---:|---:|---:|---:|
| 256 | 14.610 | 12.159 | 1.20× | 9.645 | 576 KiB |
| 544 | 15.046 | 14.289 | 1.05× | 11.660 | 1224 KiB |
| 1024 | 44.181 | 24.077 | 1.83× | 20.250 | 2304 KiB |

预先整理 V 将拷贝移到计时之外，只用来估算可优化空间。逐层都产生新 V，无法跨层复用同一个连续副本。按步长直接读的实际速度尚未测量。

### 直接调用的 CUPTI 分解

| T | FA3 准备 μs | FA3 主核 μs | FA3 合并 μs | TileOPs 整理 V μs | TileOPs 主核 μs |
|---:|---:|---:|---:|---:|---:|
| 256 | 1.759 | 14.944 | 无 | 2.528 | 10.464 |
| 544 | 1.696 | 15.232 | 无 | 3.072 | 12.672 |
| 1024 | 2.048 | 35.617 | 17.408 | 4.544 | 23.136 |

在 1024 个 patch 的直接调用中，FA3 额外启动了 `FlashAttnFwdCombine`。不能将这一组的加速比外推到其他图像尺寸或批量。

CUPTI 单独跟踪预热后 9 次直接调用，各列取对应内核中位数，丢失记录为零。将 V 换成连续输入后只剩主核。独立 CUDA Graph 用 CUDA Event 计时，每图捕获 8 次调用，每轮回放 20 次，13 轮去掉前两轮后取中位数。两种测量分开进行。[vLLM 包装函数](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/ops/vit_attn_wrappers.py#L58-L95) 在捕图时还会清零输出。

### 正确性与限制

三组请求各抽取第 1、14、27 层，按记录的形状和步长重建输入。9 份 FA3 重放均复现原生输出。TileOPs 使用原始步长或预先整理 V 的结果逐元素相同。双图第一层按 288、256 两段分别计算，两段均逐元素匹配 TileOPs 合批输出。

TileOPs 相对 FA3 的输出相对 L2 误差为 0.00087 至 0.00155，最大绝对差 0.03125。各组第一层另与分段 FP32 参考比较，FA3 相对 L2 误差为 0.00167 至 0.00168，TileOPs 为 0.00167 至 0.00169。尚未确定可接受误差，本节独立重放不覆盖端到端生成，插件验证见页首。
