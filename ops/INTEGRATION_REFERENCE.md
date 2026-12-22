# TileOPs 算子库接入 vLLM 的接口与执行语义

本文以 vLLM 0.35.0 和 tileops-vllm `ef4b53f` 为实现基线，讨论两个需要一起解决的问题。第一，怎样让已有模型在不改变权重、调度和缓存管理的前提下使用 TileOPs。第二，当一个融合内核把本应由下一层执行的计算提前做完时，怎样让两个调用方对同一份状态达成一致。

通用适配通过独立 Python 包交付，计划迁入 TileOPs 主仓。各硬件后端维护 FX 图改写和模型级适配，其中 NVIDIA 后端由 TileOPs 主仓维护。本文保留早期算子级实验的环境和数据。当前实现与迁移计划见[技术路线](INTEGRATION.md#plan)，另附 [27B 双路径示例](https://github.com/superAngGao/tileops-vllm/tree/example/qwen3.8-27b)和 [Flash-Next 实测](FLASH_NEXT.md)。

[使用约定](#requirements) · [扩展入口](#hooks) · [已有方案](#libraries) · [27B 实现](#general) · [分页 GQA](#attention-auto) · [模型融合](#model) · [实验与验收](#tests)

<a id="requirements"></a>

## 1. 使用方式与兼容性要求

希望用户在已经安装三个兼容包的环境里，把下面的代码用于原有 checkpoint。

```python
import vllm
import tileops
import tileops_vllm

llm = vllm.LLM(model=model_path, dtype="bfloat16")
```

这段代码表达的是预期的发布接口。用户在构造引擎之前导入包即可，无须改变模型名、修改模型文件、设置 `TILEOPS=1` 或逐项调用 `select()`。同一套注册逻辑也要适用于 `vllm serve`。服务启动时没有上述 Python 脚本，工作进程也未必继承前端的模块状态。因此，真正的初始化要依靠 vLLM 在每个相关进程中发现并调用插件。当前包的[普通导入](../tileops_vllm/__init__.py)没有注册副作用。能成功导入、能在模型中构造适配类、某次推理实际执行 TileOPs，三者需要分别验证。

对已有模型，替换应当保留调用方能观察到的行为。以线性投影为例，调用方会依赖输出宽度、分片方式、偏置的处理位置以及加载新权重后的结果。若插件在初始化时缓存一个重排副本，重载权重后仍使用旧副本，即使首次推理的误差为零，也不满足这一要求。本文的 27B 路径复用原参数，每次执行读取当前权重。确需打包的融合实现需要另行定义何时生成、何时失效及怎样回退。

对有状态的计算，返回值只反映了一部分行为。vLLM 决定请求使用哪一页 KV、哪一个递推槽以及何时回收它们。算子可以按引擎给出的映射读写，不能擅自重排物理页号或把某个槽永久绑定给一个请求。正确性比较必须覆盖本步输出、下一步可见的状态和本步不应触碰的槽。由此还得到一条回退规则。如果原生路径会重做某次写入，就要在这次写入发生之前决定是否回退。

最后，融合可以改变计算发生的位置。例如把投影、卷积和递推合成一次解码调用，就必须在投影之前取得原始输入。若融合还改变了当前层返回的状态，下一层也需要相应调整。选择接入点时，先找出融合需要的最早输入和最后一个受影响的消费者，再决定能否把修改限制在一个算子或一个层内。

<a id="hooks"></a>

## 2. vLLM 如何发现、选择和执行外部实现

### 2.1 从包入口到模型构造

vLLM 使用 Python 包元数据发现插件。安装 wheel 会写入入口声明，[插件加载器](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/plugins/__init__.py#L16-L89)按组查找入口，按配置过滤，再调用初始化函数。应用进程里已有一个名为 TileOPs 的 PyTorch 算子，并不会让模型中原有的 Torch 调用自动改名。适配包还得明确告诉 vLLM 从哪里调用它。

[General Plugin](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/docs/design/plugin_system.md#L46-L62) 提供一个运行注册代码的时机。该函数既可以为算子注册子类，也可以通过 [ModelRegistry.register_model](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/registry.py#L1302-L1351) 将架构名映射到模型实现或可延迟导入的类路径。本文把后者称作模型插件。注册模型决定后续构造哪个模型类，复用的子模块仍按各自的注册规则构造。模型直接调用一个 TileOPs 融合算子时，无须再为这次直接调用注册 vLLM 算子类。

Platform Plugin 的返回值不同。设备探测函数返回平台类路径，或用 `None` 表示本环境不适用。选中的平台要向引擎提供设备类型、工作进程配置、通信与注意力实现等信息。平台可以复用已有实现，但仍需对这些选择负责。[Worker 配置](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/parallel.py#L454-L462)中的 `worker_cls` 选择执行类，`worker_extension_cls` 可向执行类增加方法。若只需重新组织一段模型前向，改动进程初始化并不能直接提供所需的中间张量。

### 2.2 两种类替换为什么不能混用

[CustomOp 和 PluggableLayer](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/custom_op.py#L21-L134) 均可通过 `register_oot` 登记仓外实现，构造时按原类名查询同一张表。假设模型执行 `SiluAndMul()`，查找所用的键是 `SiluAndMul`。小写的 `silu_and_mul` 是 vLLM 内置算子注册名，而 `torch.ops._C.silu_and_mul` 是一条具体的底层调用。注册子类会影响之后经过该构造入口的实例，已经创建的对象和直接调用底层函数的代码都不会随之改变。

两者的区别在于基类替调用方完成了哪些工作。CustomOp 根据平台和配置[选择前向方法](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/custom_op.py#L172-L206)。CUDA 上的仓外子类仍可能走 `forward_cuda` 或 `forward_native`，方法名中的 `oot` 并不意味着注册后会进入 `forward_oot`。PluggableLayer 负责层类替换，具体层自行组织初始化与前向。适配者可以只改层内的一个方法，保留其余行为。普通 `nn.Module` 没有这两个基类的注册能力。

判断依据是实际调用路径。持有权重的 GemmaRMSNorm 和接收递推初态的 ChunkGatedDeltaRule 都是 CustomOp。反过来，单次普通矩阵乘法也可能藏在层的量化方法里。这种情况下，给一个名字相似的算子类注册子类不会产生任何效果。

### 2.3 专用内核选择的适用范围

在未量化 27B 模型中，[UnquantizedLinearMethod](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/linear.py#L169-L181) 初始化时通过 [dispatch_unquantized_gemm](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/utils.py#L932-L966) 取得具体实现。CUDA 分支可根据配置选择适用的 FlashInfer BF16 实现。这条路径没有读取 [register_linear_kernel](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/kernels/linear/__init__.py#L1438-L1494) 所维护的候选表。把 BF16 算子加入 `mp` 表后，原模型仍会沿原来的调用链运行。

对确实使用候选表的模型，注册才有意义。该接口按平台把内核追加到混合精度、INT8、FP8、块 FP8、MXFP8、NVFP4、MXFP4 或 MXFP6 列表。选择器还会检查硬件能力和该层的配置。追加到末尾的内核可能一直排在已有可用实现之后。若模型引入新的权重编码和 scale 语义，则还需要检查 [量化配置注册](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/quantization/__init__.py#L65-L116) 和加载阶段。只有加载格式本身需要扩展时，才考虑 [register_model_loader](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/model_loader/__init__.py#L72-L110)。

vLLM 还允许用 [IrOp.register_impl](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/ir/op.py#L240-L278) 为已有中间表示算子注册提供方。该接口区分静态平台支持与动态参数检查，再依据[实现优先级](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/kernel.py#L20-L44)选用。以 [GemmaRMSNorm](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/layernorm.py#L144-L182) 为例，层里保存的是原始权重 w，进入 IR 前已经计算了 `w.float() + 1`。当前类级适配把原始权重交给 TileOPs，并通过 `zero_centered=True` 表达这一变换。若在 IR 层复用同样的设置，内核将使用 w + 2。用全零原始权重和非零输入即可暴露这种错误。带残差时还需要比较第二个返回值和舍入位置。

MoE 也有多条入口。[插件指南](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/docs/design/plugin_system.md#L145-L162)允许对支持层级替换的路由器、专家和执行器分别注册子类。替换 Top-K 路由只会改变专家选择阶段。平台另外可以通过 [get_moe_backends](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/docs/design/plugin_system.md#L101-L109) 提供有名称的专家后端，在本文版本中这项扩展仅用于 FP8 MoE。未量化专家仍需查看[对应选择逻辑](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/fused_moe/oracle/unquantized.py)。

### 2.4 注意力实现与缓存所有权

在 [Attention 的构造函数](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/attention/attention.py#L383-L396)中，模型先取得后端类，再调用 [get_impl_cls](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/attention/attention.py#L462-L476) 构造执行对象。前者保存在 `self.attn_backend`，后者保存在 `self.impl`。它们是同一个层上的两个属性。后端还可以约定需要的缓存布局和元数据构建器。层的调用方继续传入 Q、K、V，无需知道执行对象来自哪个包。

[register_backend](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/registry.py#L360-L424) 解决从名称到实现类的映射。引擎如何挑选这个名称由另一段代码决定。相同接口还可用 `is_mamba=True` 访问独立的 Mamba 注册表。[Mamba 层](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/abstract.py#L94-L108)按声明类型取得后端，但具体层仍可自行调用卷积与递推函数。扩展元数据处理不会自动改写这些函数。跨实例传输 KV 则属于 [KVConnectorFactory](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/distributed/kv_transfer/kv_connector/factory.py#L27-L60) 的职责，本地分页读取无需介入传输。

### 2.5 Fusion Pass 与后端策略

在支持编译的模型中，后端可以将稳定的局部子图替换为 TileOPs 调用。PyTorch 注册使算子可出现在 FX 图中。后端负责定义匹配模式、适用条件和替换函数。vLLM 接收 Pass，按配置将其加入编译流程。具体见[FX 实验](#fx)和[仓库分工](INTEGRATION.md#plan)。

[CompilationConfig.inductor_passes](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/compilation.py#L742-L747) 可以在编译过程中接入额外图变换。要融合两个相邻模块，目标 Pass 必须同时看到所需运算、输入以及输出的所有使用者。若上游把一段计算折叠为不透明算子，或在 Pass 执行前已切开计算图，源码里相邻的两行代码就可能无法匹配。验证图改写时要同时记录 Pass 是否运行、匹配了多少个位置、最终执行了哪个内核。Eager 不经过这一步。CUDA Graph 只会回放捕获的操作，回放成功本身不能证明某条编译规则生效。

<a id="libraries"></a>

## 3. 主仓适配与独立插件的差别

### 3.1 FlashAttention 和 FlashInfer 如何进入自动选择

vLLM 在主仓中维护 [FlashAttention](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/flash_attn.py) 和 [FlashInfer](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/flashinfer.py) 的适配层。内核库仍可以独立发布。对第三方接入最关键的区别是，vLLM 同时维护了这两种后端的[名称映射](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/registry.py#L40-L84)和[候选顺序](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/platforms/cuda.py#L154-L179)。

例如，普通 H200 文本因果注意力会先检查 FlashAttention。在部分 SM100 因果场景中，FlashInfer 排在前面。引擎随后[过滤不兼容实现](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/platforms/cuda.py#L430-L527)，检查头维、页大小、类型和具体注意力特性。由此可以解释一个容易误判的实验结果。即使在同一台机器上分别证明原生和插件后端都能独立运行，也不能推导出自动模式会选择插件。后者还要求插件有机会进入候选列表。

### 3.2 FlagGems 的两个入口分别承担什么职责

[FlagGems 项目对三个仓库的说明](https://github.com/flagos-ai/FlagGems-vllm#relationship-with-flaggems-and-vllm-plugin-fl)区分了通用 PyTorch 算子库、面向 vLLM 的专用算子库 FlagGems-vllm，以及负责接入的 vllm-plugin-FL。真正向引擎声明入口的是第三个包。下文核对插件提交 `7f0e595`，其 [README](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/README.md#L12-L18) 标注 main 对应 vLLM 0.24.0。以下比较的是职责划分，具体实现不能假定与 0.35.0 兼容。

[包声明](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/pyproject.toml#L36-L40)中的两个入口同名，但分别由平台探测和通用插件加载流程调用。

```toml
[project.entry-points."vllm.platform_plugins"]
fl = "vllm_fl:register"

[project.entry-points."vllm.general_plugins"]
fl = "vllm_fl:register_model"
```

在常规加速器路径上，[register](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/__init__.py#L154-L183) 返回 PlatformFL 的类路径。这个平台在[更新配置时指定 WorkerFL](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/platform.py#L363-L369)，并且实现了[注意力后端选择](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/platform.py#L494-L536)。沿着 [Worker 初始化](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/worker/worker.py#L245-L308)再往下看，才会看到 [register_oot_ops](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/ops/custom_ops.py#L73-L147) 对算子和层的注册，以及按配置执行的 `flag_gems.enable` 或 `only_enable`。前者影响类构造，后者影响 PyTorch 分派。部分设备有单独路径，例如 ARM CPU 可以保留 vLLM 原生平台。

第二个入口 [register_model](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/__init__.py#L247-L317) 负责模型和配置适配。以 [Flash-Next 的注册代码](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/patches/qwen3_8_flash_next.py#L232-L274)为例，它先处理配置别名，再将模型架构映射到插件实现，同时衔接元数据和编译边界。这里既有公开的模型注册调用，也修改了引擎内部表。采用同样设计时，需要分别估算维护模型前向和跟踪这些内部变更的成本。

TileOPs 与 FlagGems 都需要在 vLLM 仓外独立交付算子。我们可以复用通用插件承载多种注册的做法。是否还要使用平台入口，则取决于谁需要控制设备与进程。TileOPs 已经能够依据[调用设备和目标](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/src/tileops/backend/_dispatch.py#L71-L95)选择具体内核。当前目标是让同一组算子适配逻辑尽可能复用这种选择能力，因而先保留 vLLM 原有的平台和 Worker。

<a id="general"></a>

## 4. 既有模型的接入实现

### 4.1 从引擎初始化到第一次调用

当前 [tileops-vllm 的包声明](../pyproject.toml#L5-L13)只使用通用插件组。vLLM 调用 `tileops_vllm:register` 时，插件先检查版本、TileOPs 是否可导入以及当前是否为 CUDA 平台。注册函数以进程为单位缓存结果。单进程模式或检测到父进程的子进程会导入适配类，执行类定义上的装饰器。注意力后端独立注册，若 `CUSTOM` 已由其他实现占用则跳过。设置了插件白名单的环境还要允许名为 `tileops` 的插件。

以 Qwen3.8-27B 为例，文本主干交错使用 48 个 GDN 块和 16 个 GQA 块，两类块都包含稠密 MLP。当前[共同检查](../tileops_vllm/compat.py)限定 `qwen3_5_text`、隐藏宽度 5120、未量化 BF16、TP1、PP1、SM90，并要求关闭批次不变模式。执行模式限于 Eager 或 `mode=0` 配合 `FULL_DECODE_ONLY`。分页注意力另有自己的检查。即使用户的 checkpoint 与实验一致，使用默认引擎配置也可能没有任何一处命中。

[适配清单](QWEN_REVIEW.md)记录了 15 个文本和 3 个视觉位置。CustomOp 覆盖 5 个位置，PluggableLayer 覆盖 12 个位置，Attention Backend 负责分页读取。推荐文本配置 `qwen27-text` 启用实测生成一致的 12 个文本位置，未配置时仅默认启用合格的两处 MLP 投影。

### 4.2 一次 MLP 前向如何经过适配层

设本次调用包含 M 个 token。门与上投影共同使用形状为 [34816, 5120] 的权重。vLLM 把输入 X 交给线性层，得到的拼接结果沿最后一维均分。省略模型其余部分，这段前向的张量关系如下。

```text
X                 [M, 5120]
Z = X @ W_up.T    [M, 34816]
G, U = split(Z)   [M, 17408] each
A = silu(G) * U   [M, 17408]
Y = A @ W_down.T  [M, 5120]
```

第 2.3 节已经说明未量化线性层为什么绕过混合精度候选表。插件选择在 [MergedColumnParallelLinear 和 RowParallelLinear 的子类](../tileops_vllm/adapters/linear.py)中先运行父类初始化，再保存该实例的 `quant_method.apply`。只有方法类型恰好为 UnquantizedLinearMethod、分片与权重形状匹配时，插件才为它安装包装函数。父层继续决定在哪里处理偏置与并行通信。当前仅验证单卡，保留父层逻辑并不能据此推断多卡正确。

执行包装函数时还要检查当前输入和当前权重。只要存在偏置、张量不连续、设备不一致、输入为空或梯度已启用等情况，插件就调用此前保存的原方法。合格输入交给 `GEMMFwdOp(trans_b=True)`，使用当前层的权重，不生成持久的转置副本。同一段代码还服务 GDN 和 GQA 的四个实验投影。两个输出投影的权重都是 [5120, 6144]，因此按形状汇总的内核计数无法区分两者。做分层归因时需要记录模块路径。

中间的激活已经有独立的 SiluAndMul 类。它接收完整的 Z，返回 A，不依赖线性层切分的实现。此处可以只覆盖 CUDA 方法。以下是与[实际代码](../tileops_vllm/adapters/activation.py)对应的控制流示意，省略算子缓存和诊断逻辑。

```python
@SiluAndMul.register_oot
class TileSilu(SiluAndMul):
    def forward_cuda(self, x):
        if not supports_this_call(x):
            return super().forward_cuda(x)
        return activation()(x)
```

这里的检查包含实验组、连续二维 BF16 输入和宽度 34816 等约束。若引擎把激活提前融合进相邻投影，模型根本不会调用这个方法。此时重新调整适配器中的条件没有作用，应该先检查融合后的调用图。相同现象也会发生在 GDN 预填充，它在自己的分派逻辑中选择后端，实际要覆盖的是 `forward_native`。

<a id="attention-auto"></a>

### 4.3 分页 GQA 的地址、写入顺序与后端选择

在 [Qwen3NextAttention 的前向](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/qwen3_next.py#L471-L495)中，QKV 投影、Q/K 归一化和 RoPE 都发生在 `self.attn(q, k, v)` 之前。直接使用后端的 [Attention 层](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/attention/attention.py#L256-L284)继承 nn.Module 和 AttentionLayerBase。它和外层 Qwen3NextAttention 都没有上述两种类级 OOT 入口。插件保留这两个对象，通过后端的 `get_impl_cls()` 提供 TileAttention。需要把 RoPE 融入注意力时，这个位置已经拿不到旋转之前的输入。

**先写入，再读取。** 当前插件沿用 FlashAttention 的读写分离约定。在需要写入且有有效槽映射时，[Attention 先安排更新](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/attention/attention.py#L591-L631)。继承的 [do_kv_cache_update](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/flash_attn.py#L1524-L1558) 按 `slot_mapping` 把本步 K、V 写入已有页。随后 `impl.forward` 根据请求页表读取缓存。清单中的 A02 是前一个操作，A01 是后一个操作。插件只覆盖 A01。如果读路径条件不满足，调用父类的读取方法即可。重新执行整个外层 Attention 则可能再次触发写入。

**物理页与张量视图。** 设物理页数为 N，每页包含 P 个 token。当前实现要求 24 个查询头、4 个 KV 头、头维 256。缓存视图为 [N, 4, P, 512]，最后一维依次存放 K 和 V。[插件读取实现](../tileops_vllm/adapters/attention.py)的核心代码如下。这里的 n 只包含本步有效 token。

```python
n = m.num_actual_tokens
k, v = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
y = reader(self.scale)(query[:n], k, v, m.block_table,
                       m.seq_lens, m.query_start_loc)
output[:n].copy_(y)
```

把原始缓存的元素步长写成 (S_page, S_head, S_token, 1)。转置后两个视图的形状都是 [N, P, 4, 256]。对请求 r 的逻辑键位置 j，查询头对应的 KV 头记为 h，通道为 d。以缓存首元素为基准，K 和 V 的地址偏移按以下方式计算。

```text
page  = block_table[r, j // P]
slot  = j % P
off_K = page * S_page + slot * S_token + h * S_head + d
off_V = off_K + 256
```

举例说明这一契约如何检验。取 P = 16，某请求的前两项页表为 [7, 2]。逻辑位置 15 在物理页 7 的最后一个槽，位置 16 直接跳到物理页 2 的第一个槽。若每头跨度为 512、每 token 跨度为 2048，且页面无额外间距，那么位置 16 的 K 在头 0、通道 0 的偏移是 65536 个 BF16 元素，V 的偏移是 65792。这个例子可以设计成非单调页表测试。按逻辑页连续读取、把 K 和 V 当作两块连续内存，都会读错数据。

页面存在间隙时需要使用真实的 S_page。[布局检查](../tileops_vllm/adapters/attention.py)要求最内维步长为 1，页跨度是 token 行跨度的整数倍，头和行满足对齐约束。满足这些条件仍需所用 TileOPs 版本支持相应布局。这里省去的是 KV 池的收集与页表重编号。最后的 `copy_` 仍会把计算结果写入 vLLM 提供的输出缓冲，因此性能归因应把这次复制计入适配成本。

**显式选择。** 分页 GQA 使用 `attention_config={"backend": "CUSTOM"}`。读取分支由 `qwen27-text` 或 `qwen27` 配置启用，单进程独立实验也可调用 `select("gqa")`。

### 4.4 GDN 的状态槽与回退边界

GDN 的预填充和单步解码共用递推数学，但 vLLM 给两条路径提供的状态形式不同。[预填充适配](../tileops_vllm/adapters/gdn.py)收到按本批序列组织的 FP32 初态，形状为 [B, 48, 128, 128]。Q、K 已经归一化，门值为 FP32，原设备上的 `cu_seqlens` 用 int32 或 int64 表示序列边界。当前实验覆盖 1 至 4 个序列、总长 2 至 1024 个 token。算子返回输出和末态，[外层代码](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2325-L2346)仍负责初态收集与末态写回。这种接口无法直接描述一个由多个请求长期共享、槽间含填充的状态池。

[单步解码](../tileops_vllm/adapters/gdn.py)则拿到整个池和本步的槽号。设槽跨度为 S 个元素，池的第一个有效槽是 1，槽 0 用作填充。TileOPs 用负一表示跳过。适配器改变的是视图基址与传给算子的槽号，调度器提供的索引不被改写。

```python
safe_slots = indices[:n].clamp_min(0)
shifted_slots = safe_slots - 1
state_view = pool[1:]
```

若索引为 [5, 0, 2]，交给递推算子的索引就是 [4, -1, 1]。对任意有效槽 i，新视图中的地址为 `base + S + (i - 1) * S`，正好等于原来的 `base + i * S`。填充行必须由内核显式跳过，不能用 Python 的负索引语义去读取末槽。这个等式只证明地址相同，仍需验证槽内排列、对齐、设备和状态类型。插件还按单次前向上下文和执行流复用[槽号转换](../tileops_vllm/adapters/gdn.py)。跨步缓存转换结果可能在调度器复用索引张量时读到上一步的请求。

单步解码先做因果卷积更新，再做递推。前者会修改历史，后者会修改 FP32 状态池。若在卷积后才发现递推不支持当前槽距，直接调用父类完整解码就会再次推进卷积历史。因此，插件先检查递推路径需要的能力、输入、状态槽距、输出对齐和别名关系。条件不满足时整段交还父类。递推可用而 TileOPs 卷积不适用时，可以让原生卷积更新一次历史，再把结果交给 TileOPs 递推。这个组合是安全的，因为两者各自只写自己的状态。

当递推实现支持指定输出缓冲时，插件传入 vLLM 预分配的输出视图。否则会清零填充行并复制结果。做[正确性检查](../tileops_vllm/adapters/gdn.py)时，插件还会抽取活跃槽建立独立的原生对照，避免对生产状态再次写入。剖析性能时要关掉这项检查，否则对照计算本身产生的收集操作会被误算为正常路径的开销。

#### 同一个 GDN 层为什么要区分三条卷积路径

在 H200、BF16、TP1、Eager 的原生 vLLM 走查中，错峰提交输入长度为 64、128 和 2 的三个请求。纯预填充时，48 层各调用一次融合的 `gdn_prefill_conv`，同时准备 Q、K、V 和门值。纯解码时，无论本步有 1 个还是 3 个请求，每层调用一次 `causal_conv1d_update`。当 1 个解码 token 与 128 个预填充 token 同批时，每层只调用一次 `causal_conv1d_fn` 处理整批。另一个包含 2 个解码和 2 个预填充 token 的批次也走同一分支。

因此，不能只根据批中存在解码请求就启用单步 Update。混批里的解码行已经由整批卷积消费，再调用一次 Update 会重复更新历史。这些计数来自[原生分支走查](CONV_PREFILL.md)，说明应当在哪里接入。它们没有测量替换后的性能。

<a id="model"></a>

## 5. 模型插件怎样组织跨层融合

### 5.1 用同一时刻的状态比较 Flash-Next

[TileOPs 的 Flash-Next 解码实现](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/models/qwen3_8_flash_next/layers.py#L451-L515)在当前层完成 MoE 输出向四路残差的注入，返回已更新的状态。[vLLM 的 NVIDIA 解码层](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/model.py#L298-L371)返回三元组 `(hidden_states, mlp_out, injection)`，把最后一次注入推迟给后续消费者。这样下一层可以通过 [combine_and_mix](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/hyperconnection.py#L252-L277) 将合并与归一化一起执行。

设 H 为注入前的四路状态，M 为 MoE 输出，J 为注入参数。下式用 vLLM 原有的 combine 表示合并，包括原实现的精度与舍入规则。它规定了应当在哪一个时刻比较两个实现。

```text
native_return = (H, M, J)
H_ref         = combine(H, M, J)
H_tile        = fused_layer(...)
compare(H_tile, H_ref)
```

把 H_tile 与 H 直接比较，会把时序差异误判为数值误差。若当前层改为返回 `(H_tile, M, J)`，下一层就会再次消费 M。简单地把后两项设为空也不安全，下一层可能需要先合并再处理 PLE，[末层 mixer 和流水线边界](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/model.py#L615-L665)也各自有消费约定。因此第一轮实验保留 vLLM 三元组，先验证没有待合并项的残差混合。后续若要提前注入，必须同步调整所有消费者，并计入失去原生合并与归一化融合的成本。

### 5.2 何时需要把接入点前移

[融合 GDN 解码算子](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/src/tileops/_ops/sequence_modeling/gated_decode.py#L155-L210)已经包含 QKVZ 与 BA 投影、卷积、递推和门控归一化。27B 的单步核心收到的是投影之后的结果。如果在同一位置接入完整融合，原有投影的开销已经发生，而且内核需要的原始输入也可能不再可用。首轮设计是在[输入投影之前](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1453-L1486)分流，复用层级 OOT，保留原生输出投影。在写入任何历史之前，先确认权重顺序、门函数、状态布局及请求槽兼容。

Flash-Next 的稀疏注意力 QSA 还揭示了另一种限制。[模型专用路径](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/qsa.py#L1001-L1056)在准备阶段就可能按槽映射写入 KV，而候选 TileOPs 算子也会更新每请求缓存。27B 的分页读取后端无法覆盖这个调用点。只有查明写入实际发生在哪个分支、哪个实现持有写入责任，并验证稀疏索引与页表兼容后，才有条件替换。当前计划保留原生 QSA。

### 5.3 何时由模型组织执行顺序

[27B 的 NVIDIA 模型](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen3_5/__init__.py#L3-L25)默认走 Eager 和可分段 CUDA Graph。该路径没有可供 Inductor Pass 改写的 MLP 子图。Flash-Next 的普通层、PLE 层和末层消费残差的顺序也有差异。两种情况都适合在模型前向中明确融合位置。

当前实验保留 checkpoint 的架构名，通过 `model_class_overrides` 指定模型子类。原生对照单独启动。子类沿用原加载器和缓存管理，仅在需要的组件内改变计算。对于可编译的模型，后端仍可用 Fusion Pass 处理局部计算。两种方式可共用 TileOPs 算子。

<a id="tests"></a>

## 6. 实验设计与证据范围

### 6.1 把后端选择和内核收益分开测量

若目标是判断分页 GQA 替换有没有收益，需要先固定其余分支。若目标是判断用户安装适配包后有没有收益，原生基线必须允许 vLLM 自动选择。两种实验回答的问题不同。现有 [bench/run.py](../bench/run.py#L41-L98) 在无插件进程指定 `FLASH_ATTN`，在 GQA 实验进程指定 `CUSTOM`，两边都把 GDN 预填充固定为 Triton。它能提供第一种对照，不能直接作为第二种实验的启动器。

以 CUDA Graph 组为例，下面是按现有脚本组织的复测命令。分别在仓库根目录的两个独立环境运行，原生环境不安装适配包。两边的 MODEL 指向相同的本地 checkpoint，输出目录应为新的实验目录。省略 `--graph` 可做相同配置的 Eager 对照。

```bash
# Baseline environment
VLLM_ENABLE_V1_MULTIPROCESSING=0 python bench/run.py \
    "$MODEL" results/native-graph native --graph --repeat 3

# Plugin environment
VLLM_ENABLE_V1_MULTIPROCESSING=0 python bench/run.py \
    "$MODEL" results/gqa-graph gqa --gqa --graph --repeat 3
```

[select](../tileops_vllm/__init__.py) 在建引擎前替换本进程的启用集合。选择 `gqa` 会同时关闭原来默认的 `gemm`，使实验只改变关注的分支。选择 `silu` 或 `norm` 还有导入点算子模块的副作用。发布前要把稳定实现的导入与注册移到插件初始化，再把分组控制留给实验。简单删除这个函数将使部分适配类失去注册机会。已经捕获的图也不会因修改 Python 集合而改变，换组时需要重新启动并捕图。

### 6.2 H200 上的固定后端对照

[历史复测](NEXT.md#gqa-接入复测)使用插件 `e695df2` 的 wheel 0.1.0.dev2 和 TileOPs `a8c7e9ac`。模型为 Qwen3.8-27B，BF16、TP1，关闭前缀缓存。数据来自该次历史实验，本文未对当前修订重新计时。

每条定长请求输入 128 个 token，强制生成 32 个。批量 B 取 1 或 4，先预热两轮。脚本计量一次完整 `llm.generate` 的墙钟时间，取计时轮次的中位数 T，再计算 `32 × B / T`。结果包含预填充和解码。图组配置为 `FULL_DECODE_ONLY`，捕获批量 1 至 4，每轮定长测试记录到 31 次解码图回放。表中相对变化由展示的吞吐值计算。

| 执行模式 | 批量 | 计时轮次 | 原生 token/s | 插件 token/s | 相对变化 |
|---|---:|---:|---:|---:|---:|
| CUDA Graph | 1 | 3 | 62.23 | 63.67 | +2.31% |
| CUDA Graph | 4 | 3 | 241.29 | 243.77 | +1.03% |
| Eager | 1 | 1 | 40.21 | 37.54 | −6.64% |
| Eager | 4 | 1 | 159.87 | 147.18 | −7.94% |

两个模式下，8 条对话生成的 126 个 token 和 5 条定长请求生成的 160 个 token 分别与原生一致。相同前缀下，选中 token 的 logprob 最大绝对差约为 0.1052。贪心选择一致只能证明这些样本没有发生分支变化，不能推出整个分布相同。需要按应用要求另外判断 logprob 差异能否接受。

共享设备上图模式的小幅正向变化与 Eager 的负向变化不足以支持默认启用。特别是 Eager 每组只有一次计时，无法估计轮间方差。复测应在独占设备上交替执行两组，保留每轮数据。若仍有差异，再分别检查主机分派时间、GPU 内核时间和额外复制。仅靠整请求吞吐不能认定减速来自某个内核。另一次 [GQA 与 GDN 组合实验](PROGRESS.md#end-to-end-checks) 的 B4 吞吐从 245.95 降至 245.36 token/s，未通过该次无回退检查。两次实验所用构建与启用范围不同，不能将差值归因于单个算子。

### 6.3 发布前仍需要的证据

**后端选择。** 在干净环境分别验证 Python 和多进程服务。未指定后端时保留 vLLM 原生选择。显式指定原生或插件后端时，核对各工作进程的实现类型、实际调用与回退原因。另测分组配置和 CUSTOM 已被占用的情况。

**状态与回退。** 在单层测试中构造非单调页表、带间距的页、请求换槽、填充行和未参与本步的旁路槽。用相同初态的两份独立缓存运行原生和候选实现。比较输出与有效状态，再检查旁路槽逐元素不变，最后连续执行下一步。对 GDN 强制触发不支持的池步长，检查完整解码回退发生在卷积写入前。对 A01 强制触发不支持的读取条件，检查已完成的 A02 写入没有重做。

**模型融合。** Flash-Next 先按单层、单请求、单 token 的 BF16 解码验证残差混合和 GDN，再连续执行普通层与 PLE 层、普通层与末层。以第 5.1 节的同一时刻状态为比较对象，检查投影权重装载与重载、四路残差、门值和下一步递推结果。通过后再扩大到整模型生成。单层重放无法证明多卡分片、跨进程调度或服务吞吐满足要求。

**性能。** 分开记录预热、捕图和真实回放。现有脚本中的物理页标记与 GQA 标记来自同一段代码，二者一致可说明经过了该分支，却不能独立证明内核内部没有重排。需用 CUPTI 复查分配、复制与额外内核，另测首 token 延迟、逐 token 延迟和吞吐。按实际负载预先确定数值容差、性能波动范围与回退条件。完成这些对照之前，保留现有两处合格投影的默认范围，分页 GQA 作为显式实验能力，Flash-Next 作为独立原型。

### 6.4 可独立检查的地址约定

下面的最小用例只依赖 Python。先按物理页、槽、头的顺序枚举数据的存放位置，在每页末尾留出两行空隙，然后用第 4.3 节的公式求地址。把页跨度误写成有效数据长度，或者将逻辑页号当作物理页号，断言都会失败。第二组断言检查递推池平移前后的物理槽是否相同。

```python
P, H, D = 16, 4, 256
table = [7, 2]
row = H * 2 * D
pitch = (P + 2) * row
starts = {}
cursor = 0
for page in range(8):
    for slot in range(P):
        for head in range(H):
            starts[page, slot, head] = (cursor, cursor + 256)
            cursor += 512
    cursor += 2 * row

for j in (0, 15, 16, 31):
    page, slot = table[j // P], j % P
    for h in range(H):
        k = page * pitch + slot * row + h * 2 * D
        assert (k, k + D) == starts[page, slot, h]

pool = list(range(9))
slots = [5, 0, 2]
shifted = [max(i, 0) - 1 for i in slots]
view = pool[1:]
assert [view[i] for i in shifted if i >= 0] == [5, 2]
```

与第 4.3 节无间隙的例子相比，这里的物理页 2 从偏移 73728 开始。两者相差 8192 个元素，正好等于前两页各两行的填充。最后的列表切片仅模拟槽号对应关系，实际实现使用张量视图。这个用例不能验证 GPU 内核实际发出的访问、回放时的动态索引或数值误差。验证这些性质仍需在真实执行路径上检查。

## 附录　27B 适配位置索引

| 位置与实验组 | 接管的计算 | 保留的行为与限制 |
|---|---|---|
| 输入查表 E01 · [`embedding`](../tileops_vllm/adapters/embedding.py) | 在 `VocabParallelEmbedding.forward` 将 ID 转成 long 前，以一维连续 int32 ID 和原始 BF16 表调用 `EmbeddingFwdOp` | 表为 248320 × 5120，依赖 vLLM 验证 ID。每次读取当前权重，保留加载、重载及输出词表投影。不覆盖 LoRA 和推测解码 |
| 稠密 MLP L01–02 · [`gemm`](../tileops_vllm/adapters/linear.py) **默认** | `MergedColumnParallelLinear.gate_up_proj` 和 `RowParallelLinear.down_proj` 使用 `GEMMFwdOp(trans_b=True)` | 只包装符合形状条件的未量化方法实例的 `apply`。复用原始连续权重，保留父层的切分、通信和偏置处理。有传入偏置时走原方法 |
| 注意力投影 L03–06 · [`proj`](../tileops_vllm/adapters/linear.py) | GDN 的 `in_proj_qkvz`、`out_proj` 和 GQA 的 `qkv_proj`、`o_proj` 共用上述 GEMM 适配，并覆盖 `QKVParallelLinear` | 按层类型和权重形状筛选。两个输出投影同为 5120 × 6144，单靠形状计数无法分辨二者。小矩阵 `in_proj_ba` 和 `ParallelLMHead` 保留原生 |
| MLP 激活 C02 · [`silu`](../tileops_vllm/adapters/activation.py) | `SiluAndMul` 调用 `SiLUAndMulFwdOp`，输入宽度 34816 | 仅二维连续 BF16 的 CUDA 分支。实验入口，尚无独立吞吐结论 |
| 归一化 C11 · [`norm`](../tileops_vllm/adapters/norm.py) | `GemmaRMSNorm` 按是否有残差选择 `RMSNormFwdOp` 或 `FusedAddRMSNormFwdOp`，使用 `zero_centered=True` 表达 `1 + weight` | 无残差支持宽度 256 或 5120，有残差只支持二维宽度 5120，需检查归一化输出及残差。依赖相应 TileOPs 接口。原生融合的 QK Norm、RoPE 和 GDN 门控归一化不能据此计入 |
| 分页注意力 A01 · [`gqa`](../tileops_vllm/adapters/attention.py) | `GQAPagedFwdOp` 读取原始页表和 K/V 视图，支持预填充和解码，结果复制到 vLLM 输出缓冲区 | 因果、24 个查询头、4 个 KV 头、头维 256。转置和拆分保留物理页号。需支持该布局的 TileOPs 版本。缓存分配、KV 写入 A02 和不支持的注意力语义沿用原路径 |
| GDN 预填充 C26 · [`gdn`](../tileops_vllm/adapters/gdn.py) | `ChunkGatedDeltaRule.forward_native` 调用 `GDNFwdOp`，返回输出和末状态。使用已归一化的 Q/K、FP32 门和状态、原设备上的 int32 或 int64 序列偏移 | 覆盖 1–4 条序列、合计 2–1024 个 token 的打包输入。测试固定 `additional_config={"gdn_prefill_backend": "triton"}`。vLLM 仍[收集初态并写回末态](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2325-L2346) |
| GDN 单步递推 D01 · [`decode`](../tileops_vllm/adapters/gdn.py) | 继承 `QwenGatedDeltaNetAttention`，只改非推测、纯解码的 `_forward_core_decode_non_spec`。把 Q/K/V 视图、门参数和原 FP32 状态池交给 `GDNFwdOp` | 需要带槽距的原地更新能力。用 `pool[1:]` 和平移后的槽号把 vLLM 空槽 0 映射到 −1。支持直接写输出时传入 `out`，否则清零填充行后复制结果 |
| 解码卷积 D02 · [`decode` 与 `conv`](../tileops_vllm/adapters/gdn.py) | 在上述递推之前调用 `CausalConv1dUpdateFwdOp(round_products=True)`，原地更新带间距的历史槽，返回的激活用于递推 | `conv` 不能单开。仅覆盖 BF16、宽度 4、无偏置、SiLU 和匹配的状态步长。卷积条件不匹配时可用原生卷积接 TileOPs 递推。预填充卷积仍由 vLLM 执行 |

完整走查见 [Qwen3.8-27B 走查表](QWEN_REVIEW.md)，融合约束见 [Flash-Next 专项分析](FLASH_NEXT.md)。

<a id="fx"></a>

## 附录　FX 图替换实验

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
