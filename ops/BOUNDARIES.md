# TileOPs 接入 vLLM 时，哪些算子在重复搬数据？

**27B 先改 D01 的状态池访问，再改同一算子的五个输入视图。** 其他模型优先核对 KDA 的共享状态处理、MHA 的分页寻址、稀疏索引历史键和多卡共享专家分片。后几项有源码依据，尚无这个模型上的性能证据。

[后续问题与验证顺序](NEXT.md) · [57 项接入清单](README.md) · [逐行源码索引](layout_sites.csv) · [历史 CUPTI 明细](LAYOUT.md) · [复扫脚本](scan_layout.py)

## 先看已测到的代价

H200、vLLM 0.35.0、Qwen3.8-27B 纯文本 BF16 TP1。下表是旧适配器 B4 解码，每步每层 GPU 忙时的中位数。GDN 有 48 层，GQA 有 16 层。分项分别取中位数，不能直接相加预测提速。

| 清单项 | 证据和根因 | TileOPs 应改哪里 | 接入仓库应改哪里 |
|---|---|---|---|
| D01 状态池，第一优先 | [旧路径](../bench/layout_audit.json) 提取活跃槽、掩码、散写共 **30.50 µs**，完整路径 53.37 µs，递推核心 5.63 µs。直接传带填充的池给[共享 Op](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/linear_attention/_delta_rule.py#L44-L93) 又会触发整池连续化及回写。后者为源码推导 | 在共享 Op 按已支持的内核和布局分流。[GDN decode](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_kernels/linear_attention/gdn/decode.py#L144-L173) 复用已有 `initial_state`、`state_indices`，内部从 `stride(0)` 取槽距，加到编译键和读写地址。保持调用者原池别名，先限单步非推测解码 | [TileRecurrent 调用处](../tileops_vllm/adapters.py#L180-L285) 直传池和槽号。命中后去掉正常路径的 `index_select / where / scatter` 状态往返。保留独立校验所需快照，不把快照放进计时 |
| D01 输入视图，第二优先 | 同一层还有 **9.40 µs** 的五次打包。卷积结果拆出 Q/K/V，另有两路门。切片本身可共享存储，多行视图被[内核入口](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_kernels/linear_attention/gdn/decode.py#L159-L173) 再次整理 | 先支持末维连续、头内紧排、token 行距不同的 q/k/v/g/beta，分别取步长，保留每个切片起点。[另一 decode 入口](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_kernels/linear_attention/gdn/decode.py#L291-L302) 不使用槽索引，不开放池更新。无需新增打包格式 | 保留 `split/view`。不预先拼接或复制。B1 可能本来零复制，必须测 B4。单独核对 `A_log/dt_bias` 的类型转换，只有静态权重才考虑在加载后转换一次 |
| D01 输出和填充 | 填充判断、掩码和输出复制合计 **6.34 µs**，不能全算作输出复制 | 可选支持 `out` 或复用调用方输出。明确无效槽的输出语义，[现有 -1 只保证不写该槽](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/linear_attention/gdn.py#L143-L152) | 原生卷积接收原始槽号。递推才将保留槽 0 和负槽映到 -1，跳过的输出清零。在确认内核保证清零前保留掩码。整段回退在卷积更新之前决定 |
| A01 分页读，A02 追加写 | [旧适配器](../PROFILE.md) 先取页再重建表。[原版直传](https://github.com/superAngGao/tileops-vllm/blob/5ec03b1/DIRECT.md) 时读端仍整理整池。两者是不同路径 | A01 按原始页号和实际步长读缓存。A02 只写当前 K/V。若未来换写端才扩展[写目标布局](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/manifest/spec/attention.yaml#L797-L802)和[写地址](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_kernels/attention/paged_cache_write.py)，保留源 token 行距支持 | [插件](../tileops_vllm/attention.py#L84-L101) 直传原始表和 K/V 视图。布局不支持就选原生读。保留原生 `do_kv_cache_update`，追加只写一次。运行时仍负责分配页、长度和槽号 |

**D01 的最小改动**　池为 `[P,48,128,128]` FP32。实测槽距 851968 个元素，逻辑大小 786432 个元素，每槽有效载荷 3 MiB。内核用 `pool_base + slot × 851968 + 槽内偏移` 定位，不能把逻辑大小当作实际槽距。每个有效槽独占写入，最后一个槽只需覆盖有效数据。固定 B4 扩大 P，检查时间和临时显存是否随池容量增加。再固定 P 改变活跃槽数，以区分整池复制和逐槽更新。现有实验补丁尝试过槽距适配，下表及建议以未打补丁的主仓代码为准。

## 清单外哪些算子有相同风险

下表是对 TileOPs 源码和规格的静态核对。**要求连续**说明当前不接受某些视图，不能据此断定运行中发生过复制。各项只有匹配真实调用布局才值得实现。

| 具体入口 | 限制及触发条件 | 建议改动和边界 |
|---|---|---|
| [KDA](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/linear_attention/kda.py#L136-L165) | 和 D01 共用 `_delta_rule.py` 的整池处理。[decode](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_kernels/linear_attention/kda/decode.py#L144-L170) 还会转置打包。未用门参数时取 `state.view(-1)[:1]`，带填充的多槽池可能无法展平 | 给 KDA 单独接入槽距，在其内核支持前保留原路径。占位参数改为独立的小缓冲或可直接访问的单元素视图。分别测单步、多步与回滚，不能因 GDN 可用就全局删除连续化 |
| [MHAPagedFwdOp](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/attention/mha.py) | 输入是三维行池。[普通内核](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_kernels/attention/mha/decode_paged.py#L449-L456)与 [WS](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_kernels/attention/mha/decode_paged_ws.py#L85-L91) 都声明紧排 K/V，页号乘逻辑页长。Op 没有显式整池复制，但调用方可能被迫打包 | 可合并页和行时保留三维视图，内核读实际行距、头距。页间有空隙时仅凭三维视图不能恢复物理页距，需要另接四维视图或明确页距。保持现有紧排调用，未支持时在上层回退 |
| [MLAPaged](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/manifest/spec/attention.yaml#L641-L657)、[DSAPaged](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/manifest/spec/attention.yaml#L913-L935)、[MLA 写入](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/attention/mla_cache_write.py#L105-L125) | 两个读算子要求连续的压缩缓存，写端要求连续可写的目标。MLA 写前还可能整理本轮 `kv_c/k_pe`。DSA 的 uint8 记录有专用编码 | 先量真实页距和记录长度。读端只扩展物理寻址，保留量化格式及 scale。写端只在目标不兼容时单独扩展槽到地址的映射。不能把压缩记录当普通 K/V 两半 |
| [PagedKVCacheGatherFwdOp](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/attention/paged_cache_gather.py#L89-L123) | [源池要求连续](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/manifest/spec/attention.yaml#L969-L980)。非连续 `out` 会分配临时结果再写回 | 取出指定行本身是算子功能。先给内核传输出行距，直接写目标切片。若源池有填充再加页距。普通分页 Attention 无需先调用 gather |
| [GatedPoolCompress](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/manifest/spec/attention_indexing.yaml#L120-L128)、[BlockIndexPrepare](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/manifest/spec/attention_block_index_prepare.yaml#L12-L20) | 前者已有 `state_slots`，但两个状态池均要求连续。后者的环形缓冲和块键按批次排列，均原地更新 | 前者从两份池各取槽距，按同一槽号定位。后者先确认批次行是否等于持久槽，不相等才增加槽映射。只改压缩或索引准备阶段，验证环绕、换批和未选槽 |
| [IndexedAttentionDecode](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/sequence_modeling/indexed_attention_decode.py#L52-L84)、[融合 GDN Decode](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/manifest/spec/sequence_modeling.yaml#L268-L285) | 前者按批次位置读写两份缓存，后者在一次调用中更新卷积和递推状态。两者均要求紧排的批内缓存 | 先确认是否需要持久池。位置索引不能代替物理页表。若接口已融合写入，不得再执行外部写入。两个状态要分别支持寻址，无法一次满足时保留原有分步调用 |
| [SSDRecurrent](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/mamba/ssd_recurrent.py#L52-L75)、[Mamba2](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/mamba/mamba2_fwd.py#L171-L181)、[SelectiveScan](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/mamba/selective_scan.py#L116-L128) | SSD 原地更新连续批内状态。后两者可能整理传入的初态。它们并不都接收带槽号的池 | 批内状态只需处理批距及输入切片。只有接收整池、且批次顺序与物理槽不同的接口需要额外槽索引。先测真实传入范围 |
| [GLA](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/linear_attention/gla/fwd.py#L99-L110)、[DeltaNet](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/linear_attention/deltanet/fwd.py#L102-L112) | 入口会整理 token、初态和偏移。当前接口按序列返回末态 | 先把行距传到实际执行内核，必要时允许初态批距。保留末态返回语义。没有持久池证据时不引入原地散写 |
| [NGramHash](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/sequence_modeling/ngram_hash.py#L82-L106) | 已把 context 行列步长传入调用描述，原始可写 context 直接交给内核 | 可作为槽池设计参考。继续复用现有约定，仅做布局切换与回滚回归 |

## 历史键、分片权重与长序列激活

以下是其他模型或布局中的候选问题。按数据何时变化来决定改动位置，避免把每步会变的输入缓存起来，也避免给所有算子统一添加步长参数。

| 清单项或相邻算子 | 哪一步可能多搬数据 | 具体改法 |
|---|---|---|
| C36、C37 稀疏索引 | [FP8LightningIndexer](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/attention/fp8_lightning_indexer.py#L85-L114) 不传 scale 时会量化整份传入的 K。即使给了 scale，也会整理 K 和 scale。[TopK](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/attention/topk_select.py#L91-L109) 对非连续 logits 另有复制 | 先确认传入范围。若每步提交历史键，在写索引缓存时只量化新增键并保存配套 scale。评分端复用 FP8 Q/K 和 scale，优先支持带行距的键。真正分页、物理页不相邻时还需显式页表和长度，单靠步长不够。TopK 只处理分数和索引，验证 offset、尾部和并列顺序 |
| C28、C39 专家，C15 路由 | [专家规格](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/manifest/spec/moe.yaml#L51-L64) 要求连续权重、int32 ID 和 FP32 权重系数。未发现这些约束本身会强制每步复制所有专家 | 路由端直接产出匹配的 ID 和系数。保留必要的专家排序与 token 分发。在权重加载、分片完成后一次性准备不变的布局，先检查是否已匹配。不要把路由融合和权重整理合为一项 |
| 清单外的 [FusedMoESharedExpertFwdOp](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/moe/fused_moe_shared_expert.py#L114-L132) | 提供共享权重且 TP > 1 时，forward 内每次 `cat` 两段 gate/up，另对 down 列分片做连续化。**与上行普通专家分开** | 让接入方在每个 rank 加载后生成本地分片。现有入口按完整权重再切，需另支持已分片输入或独立预处理入口，避免二次切分。换权重时刷新，保留归约。验收看第二步起是否仍有权重拼接 |
| 清单外的 [Embedding](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/indexing/embedding.py#L79-L94) | `max_norm=None` 时会对非连续权重整理整张词表，即使只查几行 | 末维连续的带填充词表优先让内核按行距查表。也可在加载时准备只读布局，先检查和 LM Head 的权重共享。开启 max_norm 时保留原地更新，不能缓存过期副本 |
| 量化矩阵乘 [BMMFP8](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/gemm/bmm.py#L175-L209)、[GEMM](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/gemm/gemm.py#L243-L255) | BMM 的 B 若不满足 K 最内层，可能逐次转置或打包。量化 GEMM 还会规范化 scale | 常量 B 在加载时按 K 最内层准备，核对 `trans_b` 和 scale 轴。动态 B 先测出现频率，再决定是否另加内核布局。不能把这些风险套到已测 BF16 线性组 |
| C27 编码器注意力、[MLA varlen](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/attention/mla.py#L250-L256)、[NSA varlen](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/attention/nsa.py#L224-L229) | [Dense](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/attention/gqa/dense.py#L108-L112) 和 [Varlen](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/attention/gqa/varlen.py#L191-L205) 等入口整理 Q/K/V。宽投影切片可能复制整段序列 | 让实际命中的内核接受各自 token 行距和起点，保留独立 Q、KV 偏移和头布局。先在长序列测切片与紧排两组。这里的数据量随输入长度变化，无需引入页管理 |
| C25、C33 分组量化与拼接 | [Concat](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/indexing/concat.py#L51-L60) 可能先复制切片再拼接。[FP8 非原地入口](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/quantization/fp8_quant.py#L99-L117) 还要求紧排输入。拼接输出已连续时不会再次复制 | 先复用 `out_q`。若中间拼接确实昂贵，量化内核直接读两段输入并写最终码和 scale，测试量化组跨分界的情形。[原地路径](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_kernels/quantization/group_quant.py#L196-L219) 已支持一类行距，不要重复改 |
| C16、C17 卷积，C18–C21、C40 多流残差 | [卷积](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/convolution.py#L205-L215) 会整理输入和权重。[多流残差](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/sequence_modeling/hyper_connection.py#L310-L321) 的部分路径会整理 x、残差和混合矩阵 | 静态卷积权重一次准备，激活先量 channels-last 的实际转换。多流残差保留广播视图，按 Pre、Post、融合入口分别核实。只对高频非连续输入扩展内核 |
| 清单外的 [采样](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/sampling/_base.py#L10-L19) 与[推测采样](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/sampling/chain_speculative_sampling.py#L68-L75) | 裁剪词表或批次后 logits、概率矩阵可能有行间隙 | 先对照有效词表与实际行距。只在观察到整行打包时支持行距，屏蔽填充列，保留 RNG、拒绝采样和有效词表语义 |

## 其余清单项，哪些先不动

| 清单项 | 结论和准入条件 |
|---|---|
| D02、相邻的卷积预填充 | [两条路径](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/manifest/spec/mamba.yaml#L125-L197) 的可写卷积历史都要求连续。[更新入口](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/mamba/causal_conv1d.py#L252-L269) 还会整理当前 x。[27B 实测](GDN.md#d02-卷积历史由卷积更新) 历史步长为 (1703936, 1, 10240)，更新内核的 view 无法合并后两维。纯预填充命中原生融合卷积。若接入单步更新，需要支持历史和 x 的实际步长，保留 `conv_state_indices`、接受长度和填充约定。不要把卷积历史交给 D01，当前保持原生 |
| C26 GDN prefill | [vLLM 在 OOT 调用外](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2325-L2346) 已经提取和写回批内状态。[适配器](../tileops_vllm/adapters.py#L137-L160) 主要核对门从 FP32 降精度和偏移转 int64。若原本就是 int64 不算复制。[隔离测试](GDN.md#c26-预填充的门精度与吐词分歧) 未能仅靠门舍入复现分歧，后续分开复核输出和末状态 |
| L01–L06，L07、L08 | [连续性守卫](../tileops_vllm/adapters.py#L65-L88) 已限制 BF16 路径。旧回放中 L01–L06 未发现新增独立复制。保持 `trans_b=True`，不改权重。L07 小投影、L08 词表头另测，未沿用前六项结果 |
| C02–C11、C24、C29–C32、C34 | [已接入的激活和归一化](../tileops_vllm/pointwise.py) 对布局有守卫，校验用 clone 不计入正常推理。C29 若需要交换两半，优先让内核选择 gate 侧，避免 `cat`。其余先解决公式、残差、分片、通信或融合边界，暂无整池问题证据 |
| C12–C14、C22、C23、C35 | [门控 norm](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_kernels/norm/rms_norm_gated.py#L250-L276) 已支持部分行距。[RoPE](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/rope.py#L155-L189) 某些原地切片先复制后写回。[融合 QK norm/RoPE](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/norm/fused_qk_norm_rope.py#L125-L154) 需要可写紧排 QKV。优先保留原生融合。若要接入，按实际 QKV 行距读写并验证未旋转区、V 和相邻切片不变。C35 另外核对写槽，K 只旋转一次 |
| C38，C41–C46 | 前者需要静态 KV 生命周期和窗口语义，光有步长不够。后六项当前清单缺少直接对应算子，先确认功能匹配。均不据此立项改布局 |

## 如何复核和验收

1. **找出第一处实际搬运。** 在插件、Op 入口、编译程序调用前分别记录 shape、stride、storage offset、起始指针、dtype 和实际访问范围。使用同一份数据比较紧排、带填充、交错、起点偏移和不支持的布局。视图与底层存储共享时不要仅凭 `reshape`、`flatten` 或 `contiguous` 推断复制。
2. **确认是哪层在处理数据。** [执行器](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/op_base.py#L1032-L1063) 可能先处理对齐并回写。即使行距正确，起点未对齐也可能触发[对齐副本](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/_aliasing.py#L123-L149)，需在插件构造切片时检查地址。[命名 target](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_ops/op_base.py#L1139-L1147) 还会规范化非写入参数。内置实现需另查具体 Op 和内核。支持新布局时把影响代码生成的步长加入编译键，固定 shape 交替切换布局，核对缓存复用。不要全局删除转换或放宽全部规格。
3. **验证原地行为。** 校验有效槽更新一次、未选槽和填充字节不变、输出别名及原池内容。覆盖乱序、多步、跨页、不同长度、图补齐和无效槽。若替换 A02，按 `slot_mapping.numel()` 裁剪新 K/V，跳过 -1，保留先写后读依赖。先配原生读验证写端。写完后只能改选只读计算，不重跑整层。
4. **再看性能。** 同 GPU、同池容量、同输入，分别记录命中、CUPTI 核心和外围操作、临时显存、整图及端到端吞吐。校验快照与计时分开。对历史键改变上下文长度，对权重比较加载与稳态，对状态池分别改变池容量与活跃数。只有功能和直接收益均通过的路径才默认放行。

### 范围与复现

静态快照固定为 [TileOPs 97dff3e4d](https://github.com/tile-ai/TileOPs/tree/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops)。扫描 `_ops` 138 个和 `_kernels` 315 个 Python 文件，以及 `manifest/spec` 28 份 YAML。代码中共 295 个显式 `.contiguous()` 调用位置，规格中 17 个显式标记可写的输入有 15 个同时要求连续。这些候选位置包含反传、回退和辅助代码，不能当作 295 次实际复制。例如索引中的 [pool.clone()](https://github.com/tile-ai/TileOPs/blob/97dff3e4d7a7ba5880352adbd2ecdb1e7e951767/src/tileops/_kernels/attention/gqa/paged.py#L1053-L1071) 只用于提供自动调优样本。动态声明的原地语义、隐式重排、特定硬件路径仍需人工复核。历史实测基于 `a90052913`，不代表整仓都跑过 GPU。

在接入仓库根目录安装 PyYAML 后执行 `python ops/scan_layout.py ../TileOPs --check`。脚本从本地 Git 对象读取固定提交，不切换工作树。移除 `--check` 可重新生成源码索引。索引中的 `manifest/spec` 行描述输入约束，Python 行描述调用位置。
