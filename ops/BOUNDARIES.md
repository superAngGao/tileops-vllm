# Qwen3.8-27B 算子改动决策表

**先改 A01 的读路径，保留 A02 的原生写入。** 当前目标是消除读历史 K/V 时的整池复制。单独换写入算子不会改变读端的复制量。D01 的递推状态原地更新独立立项。独立审阅已完成。H200 两轮回放均显示 #3417 直传消除了整池复制，B1 读端较快，B4 读端仍慢于原生。

适用范围为 vLLM 0.35.0、Qwen3.8-27B 纯文本、BF16、TP1、H200，TileOPs 基线 `a90052913`。[清单编号](README.md) · [布局排查](LAYOUT.md) · [GQA 同卡对照](https://github.com/superAngGao/tileops-vllm/blob/5ec03b1d5738fa65e53e269177b7464b2518e350/DIRECT.md)

## 一个新增 token 经过哪些环节

以页长 832、已有 128 个 token、首个逻辑页映射到物理页 7 为例。vLLM 准备写槽 `7 × 832 + 128 = 5952` 和本次可见长度 129。写端只写入槽 5952 的 K/V。读端按 `block_table[请求,0] = 7` 和长度 129 访问历史与本次 K/V，查询边界来自 `query_start_loc`。写入后的长度由运行时提供，读算子不递增长度。

当前 [FlashAttentionBackend](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/flash_attn.py#L464) 将写入与计算分开。[Attention.forward](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/attention/attention.py#L591-L629) 先安排更新，随后执行注意力。插件继承 [do_kv_cache_update](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/flash_attn.py#L1524-L1558)，只替换 [forward](https://github.com/superAngGao/tileops-vllm/blob/5ec03b1d5738fa65e53e269177b7464b2518e350/tileops_vllm/attention.py#L18-L89)。这里的 **append 是追加新 token 的动作**，运行时负责安排位置，一次 write 把当前 K/V 写入显存。[TileOPs 说明](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/attention/gqa/paged.py#L29-L62) 指定可用 `PagedKVCacheWriteFwdOp` 完成此写入。当前链路无需再调用一个 append kernel。

## 改动位置与能力边界

| 清单项与职责 | 负责的数据和动作 | 改哪里、何时改 | 不能跨过的边界 |
|---|---|---|---|
| 运行时分配与映射 | [分配缓存](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/utils.py#L596)、[分配请求块](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_manager.py#L428)、[计算写槽](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/worker/gpu/block_table.py#L419-L432)，提供页表、长度及物理布局 | 本轮保持 vLLM 原样。若要独立存放 K、V，需协调分配、读、写及缓存复用 | 算子不能擅自换底层存储、分配新页或改请求长度 |
| A02 追加与写入 | `slot_mapping` 指定新 K/V 落点，原生 `reshape_and_cache_flash` 原地写 | **保留原生**。若要替换，在插件覆盖 `do_kv_cache_update`，保留更新顺序和依赖，同时改 [写端规格](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/manifest/spec/attention.yaml#L797-L810) 和[写内核](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_kernels/attention/paged_cache_write.py)，支持交错目标视图的步长和偏移 | [现有支持](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/attention/paged_cache_write.py#L60-L95) 针对来源 token 的行步长。目标 K/V 要求连续且可写。按 `N=slot_mapping.numel()` 裁剪带填充的新 K/V，BF16 缓存不传量化 scale。不能只写临时副本，不能重复写入或重复旋转 K |
| A01 分页读取 | Q、K/V 视图、原始物理页表和有效长度 → 注意力输出 | **优先**。在 [GQAPagedFwdOp](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/attention/gqa/paged.py#L226-L245) 分流布局，在 [B1](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_kernels/attention/gqa/paged_decode_bs1.py)、[通用](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_kernels/attention/gqa/paged.py)、[WS](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_kernels/attention/gqa/paged_ws.py) 各自核对寻址、拷贝和编译缓存键。仅为已验证的实现放行 | 读端不修改缓存。此次不加必填参数，不改分配、写入或 softmax。可选 `out` 只省输出复制 |
| 显式 gather | [PagedKVCacheGatherFwdOp](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/attention/paged_cache_gather.py#L25-L36) 把给定范围复制到独立输出 | 下游需要密集输出时才考虑，先检查源缓存连续性。旧适配器自做 `index_select`，未调用该 Op | 标准分页读取不要求先取页、重编号或重建页表 |
| D01 GDN decode | [递推](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2675-L2703) 读取旧状态，计算输出并更新选中槽位 | **独立优先项**。先让[共享 Op](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/linear_attention/_delta_rule.py#L44-L92) 和 GDN 内核支持带填充的状态槽距。再单测 [QKV 和门控打包](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_kernels/linear_attention/gdn/decode.py#L159-L174) | 更新属于递推。原生卷积保留原索引。直传 TileOPs 递推时把 `≤0` 映为 `-1`，对跳过的输出另行清零。不能与 KV 写入共用槽号假设，不能改变共享 KDA 默认行为 |
| D02 卷积更新 | [CausalConv1dUpdateFwdOp](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/_ops/mamba/causal_conv1d.py#L225-L268) 维护卷积历史，和 D01 的 FP32 状态不同 | 保留原生。替换时先查 `conv_state` 槽距和通道步长，再改[可写规格](https://github.com/tile-ai/TileOPs/blob/a9005291323f93374b4e3fd85eeec63ebd44fff7/src/tileops/manifest/spec/mamba.yaml#L197)及卷积内核 | 若改用 TileOPs，必须单独处理卷积填充槽。整段回退在卷积前决定，避免已更新一次又重跑 |
| C26 GDN prefill | [vLLM](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2325-L2346) 在当前调用外准备活跃状态并写回 | 在 GDN prefill 单测门控 dtype、偏移与末状态。保留现有状态交接 | 不能把原生已有的数据搬运算成插件新增成本 |
| 其余候选 | L01–06 GEMM、C02/C11 激活与归一化、C12–14 融合路径、C28/C39 专家、C36/C37 索引 | [逐项边界](LAYOUT.md)。先查命中和实际拷贝，再决定是否改权重预处理、激活布局或历史索引管理 | 不能仅凭 `.contiguous()` 调用判定发生拷贝。稠密 27B 不提供 MoE 和稀疏索引性能证据 |

## [上游 #3417](https://github.com/tile-ai/TileOPs/pull/3417) 的取舍

建议复用 [cc216b740 的布局识别](https://github.com/tile-ai/TileOPs/blob/cc216b740696a6d5c111b87dc50c2a73982b59ee/src/tileops/_kernels/attention/gqa/paged_layout.py#L8-L50) 和按布局编译的做法，先用于 A01。外部 Op 调用签名不变，内部接口改收四维 K/V。对于本次 BF16 布局，物理页距为 832 行，token/head 步长分别为 2048、512 个元素，V 比 K 偏移 256 个元素。三维视图足以表达它。逻辑页长用于查页表，物理页距用于算地址，二者分开后也能处理整行填充。

- **接入条件**　[本分支](../tileops_vllm/attention.py#L70-L91) 检查私有标记 `supports_interleaved_kv`，该提交没有此标记，原样安装仍会取页。本次验证使用[直传分支](https://github.com/superAngGao/tileops-vllm/blob/5ec03b1d5738fa65e53e269177b7464b2518e350/tileops_vllm/attention.py#L70-L88)和独立的 PR 源码，勿叠加旧补丁。
- **需要补测**　[新增测试](https://github.com/tile-ai/TileOPs/blob/cc216b740696a6d5c111b87dc50c2a73982b59ee/tests/ops/test_gqa_paged.py#L662-L701) 检查输出、指针和布局切换，采用页长 64。建议补入页长 832、24/4 头、D256 的混合长度预填充、跨页与图回放。另测起始地址偏移 2 字节但行和头步长对齐的 BF16 切片。当前检查步长，还需验证 TMA 实际起始地址对齐。这是待测风险，未在本次实测中观察到故障。K/V 步长不匹配会退回连续化。建议插件在读前判定，不支持的布局直接用原生读端。

## 独立审阅后修订

独立审阅者对照 vLLM 和 TileOPs 源码，认可 A01 优先、A02 保留原生。按审阅意见明确了三个边界。

- **回退时机**　A02 已写完时，在发起 A01 计算前判定布局是否受支持，必要时调用父类只读 `forward`。禁止捕获 CUDA 执行错误后重跑整层。
- **写入契约**　写槽数界定本次输入长度，跳过无效槽。保留 vLLM 用于保证先写后读的依赖，不能靠两次独立调度碰巧有序。
- **递推状态**　保留原生卷积的索引语义，递推阶段单独转换填充槽并清零相应输出。整条路径的准入检查要在任何原地更新前完成。

## H200 上的 #3417 与原生对照

固定 TileOPs `cc216b740` 和[直传插件 5ec03b1](https://github.com/superAngGao/tileops-vllm/blob/5ec03b1d5738fa65e53e269177b7464b2518e350/bench/run.py)，只开 GQA。原生进程不装插件。两组均保留原生写入，缓存池 128 页，每请求输入 128、生成 32 个 token。每次启动独立引擎，每批预热 2 次，计时包含预填充与 31 次解码图回放。吞吐按整批输出数除以耗时中位数计算。

| 运行顺序与次数 | 批量 | 每层读端 µs 原生 → PR | 请求吞吐 token/s 原生 → PR | 变化 |
|---|---|---:|---:|---:|
| PR 先跑，各 7 次 | B1 | 12.44 → 8.93 | 58.75 → 62.65 | +6.64% |
| PR 先跑，各 7 次 | B4 | 13.02 → 15.11 | 242.40 → 240.12 | −0.94% |
| 原生先跑，各 15 次 | B1 | 12.44 → 8.96 | 58.26 → 62.73 | +7.68% |
| 原生先跑，各 15 次 | B4 | 13.06 → 15.18 | 225.42 → 239.89 | +6.42% |

CUPTI 在计时完成后另跑，取第 5、12、19、26、31 次回放。每次先对 16 层求平均，再对五次取中位数。统计范围从 `reshape_and_cache_flash` 结束到 `_fused_sigmoid_gate_mul` 开始，仅计 GPU 忙时，排除写入及输出门控。[逐次数据](../bench/boundary_evidence.json)中的 `logical_kv_bytes` 为 K/V 逻辑容量 416 MiB，不能当成实测复制量。

- **确认消除了什么**　两轮每个采样层只看到两个 GQA 内核和一次输出复制。没有发现 `indexSelect`、重建页表或两次整池 K/V 布局转换。原生写入未变。与历史直传的区别可定位到读路径。
- **还差在哪里**　B4 的核心约 13.92–13.95 µs，已高于原生读端。额外的 `output[:n].copy_(y)` 约 1.20 µs。增加可选 `out` 值得单测，即使省掉这次复制也无法单独填平 B4 差距。上游 PR 的 B4 交错布局 298.14 → 13.21 µs 是 64 页、KV 长度 159 的算子对照，不能换算成模型提速。
- **吞吐的证据边界**　第一轮原生 B1 前四次约 545 ms，后三次约 508 ms。B4 吞吐变化在两轮间反向。另采的整图首末 GPU 事件跨度中位数，两轮都是 B1 缩短约 0.03–0.06 ms，B4 增长约 0.07 ms。解码图变化无法解释整次请求的全部差异，预填充与主机开销尚未拆开。暂不据此承诺端到端加速。
- **正确性**　每轮 8/8 条对话共 126 个生成 token、定长 B1 的 1/1 条及 B4 的 4/4 条均与原生逐 token 一致。首个预填充样本 `[102,24,256]` 相对 L2 为 `4.62e-6`，最大绝对误差 `9.77e-4`。所选 token 的最大 logprob 差为 0.1052。生成一致不代表逐元素相同，也未覆盖超过 832 的跨页生成。

**复现方式**　沿用[直传实验环境](https://github.com/superAngGao/tileops-vllm/blob/5ec03b1/bench/container.sh)，将 TileOPs 源码和脚本中的版本校验一同切到上述 PR 提交。用 `PYTHONPATH` 指向该源码的 `src`。下列命令分别在干净的原生环境和安装直传插件的环境执行，预建输出目录。第二轮调换顺序，目录名换为 `reverse3417ref`、`reverse3417`，次数改为 15。

```bash
# 第一轮先运行直传插件，再运行原生对照
python bench/run.py "$MODEL" results/verify3417 gqa --graph --gqa --repeat 7 --cupti
python bench/run.py "$MODEL" results/verify3417ref native --graph --repeat 7 --cupti
# 切回本报告分支，读取两个轮次的四份结果。历史联合实验可通过 --legacy 另行传入
python -m bench.boundary_summary results
```

## 怎么验收

1. **先隔离读端。** 冻结同一份已写入的真实缓存、Q、页表和有效长度，比较原生、原版直传和候选读内核。当前视图步长为 `(1703936,2048,512,1)`，页距恰为 `832 × 2048`，前两维可合并为视图。保留三维寻址，正确处理 token/head 步长及 V 起点偏移。页间另有 padding 的布局单独处理，写入已完成时可在 `forward` 内回退到原生只读计算，禁止重跑整层。A02 的写端回退须在写入前决定。
2. **分开判定数值与速度。** 覆盖非顺序页、跨页、短尾、不同长度、预填充和解码。图补齐时检查有效 Q 行数与末偏移匹配，尤其是 B3 复用 B4 图。核对每个实际命中的变体、读前后缓存内容、输出误差及逐 token 结果。原版直传 B4 两次布局复制每层 579.89 µs，32 页时为 147.77 µs，核心约 14 µs。以相同页池、相同输入复测 CUPTI 和吞吐。[旧补丁](../patches/tileops.patch)的五组联合试跑曾出现 GQA 首样本相对 L2 约 0.552，见[样本摘录](../bench/boundary_evidence.json)。该结果不能单独定位根因，也不属于上游 PR。
3. **仅在决定替换 write 时单测写端。** 比对原生与候选的物理落点和读回值，检查跨页、非连续物理页、跳过槽、缓存别名、未写区域及每步只写一次。写槽为 int64，-1 跳过，有效槽互异且在界内。先用原生读端验证，随后才做联合运行。D01、D02 分别检查多步乱序槽、重复填充、未选槽和原池别名。
