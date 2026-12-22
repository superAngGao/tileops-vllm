# TileOPs 接入 vLLM 的技术路线

<a id="requirements"></a>

## 1. 接入目标与 vLLM 扩展入口

1. **安装后自动注册。** 安装 vLLM、TileOPs 和适配包后，vLLM 启动时加载插件，无需设置 `TILEOPS=1`。分页注意力由用户显式选择后端。
2. **兼容已有模型。** 保留原模型名、checkpoint 和调用方式。满足设备、精度和布局要求的计算使用 TileOPs，其余调用沿用原实现。
3. **保留 vLLM 的资源管理。** 请求调度、KV Cache 和递推状态仍由 vLLM 管理，TileOPs 按引擎提供的映射读写。
4. **支持模型专属融合。** 允许特定模型合并多个计算步骤、改变中间结果的传递方式，同时复用未参与融合的 vLLM 组件。

<a id="libraries"></a>

### 其他算子库的接入方式

[FlashAttention 和 FlashInfer](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/platforms/cuda.py#L154-L179) 的适配和后端选择逻辑由 vLLM 主仓维护。[FlagGems](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/pyproject.toml#L36-L40) 与 TileOPs 最接近，两者都通过仓外插件接入。

**FlagGems 同时注册算子和模型。** [Platform Plugin](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/platform.py#L363-L369) 通过 [`get_attn_backend_cls()`](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/platform.py#L494-L534) 选择注意力后端，并指定 [Worker](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/worker/worker.py#L261-L302) 注册 OOT 算子。Worker 还可启用 [FlagGems](https://github.com/flagos-ai/FlagGems/blob/c6ad696e28d058abe579d70002e5beaddc241583/src/flag_gems/runtime/op_registrar.py#L264-L300)，在当前进程内替换指定设备上的 ATen 算子实现。[General Plugin](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/__init__.py#L247-L317) 注册模型及配置。

**TileOPs 的通用算子适配仅使用 [General Plugin](../pyproject.toml#L12-L13)。** 算子和层通过 OOT 接口注册，注意力后端通过 [`register_backend`](../tileops_vllm/__init__.py#L28-L37) 注册并由用户显式指定。模型专属融合通过 `ModelRegistry` 接入。vLLM 保留原生平台，TileOPs 在内部选择设备内核，避免重复分派。适配包不覆盖 ATen 实现，以免影响未接入的模块和原生回退路径。

<a id="hooks"></a>

### vLLM 如何调用仓外实现

[General Plugin](https://docs.vllm.ai/en/v0.35.0/design/plugin_system/) 提供集中注册入口。vLLM 启动时从 `vllm.general_plugins` 发现适配包，在模型构造前调用 `tileops_vllm.register()`。各进程在此集中调用下列注册接口。

**算子与层。** [CustomOp.register_oot](https://docs.vllm.ai/en/v0.35.0/design/custom_op/#register-a-new-customop-in-oot-device-plugins) 和 [PluggableLayer.register_oot](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/custom_op.py#L32-L100) 按原类名注册子类。模型照常构造原类，vLLM 在构造时返回仓外实例。前者按平台分派前向方法，后者允许定制层内方法或子模块。

例如，模型仍构造 `SiluAndMul()`。插件注册后，vLLM 创建 `TileSilu` 实例，由它判断本次调用能否交给 TileOPs。

**专用内核与后端。** [register_linear_kernel](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/kernels/linear/__init__.py#L1438-L1494) 将实现加入对应平台的量化或混合精度候选表。[register_backend](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/registry.py#L360-L424) 登记注意力后端，Attention 层根据引擎选中的后端创建执行对象。

**模型。** [ModelRegistry.register_model](https://docs.vllm.ai/en/v0.35.0/contributing/model/registration/#out-of-tree-models) 将架构名映射到模型类。选中该架构后，vLLM 构造插件提供的模型，由模型决定哪些组件复用原生调用、哪些计算直接交给 TileOPs。

<a id="design"></a>

## 2. 通用算子替换与模型专属融合

**保留既有模型结构时，优先替换通用组件。** 同一适配器可供多个模型复用。如果层支持 Layer OOT，且融合后输入、输出和状态约定不变，适配器就可以直接调用层内融合算子。

**需要按模型重组计算时，通过 ModelRegistry 注册自定义模型。** 例如，Flash-Next 的四路残差混合位于普通模块内，模型子类可直接替换该模块。若进一步融合投影和残差注入，还需要同时调整投影和残差的消费方式。这段逻辑写在模型的前向代码中，通用适配器不按模型名选择融合策略。

### PyTorch 注册与 vLLM 注册的分工

TileOPs 根据非组合算子的规格生成 [PyTorch 自定义算子](https://github.com/tile-ai/TileOPs/blob/92e532a891e5df870cb5b29765bf578951c72b88/docs/design/ops-design.md#L334-L348)，让 `torch.compile` 在图中保留 `tileops::` 节点。已有模型不会因此自动调用 TileOPs。vLLM 的 OOT 接口负责把已有组件的调用转给适配器。自定义模型可直接调用同一套 TileOPs 公开接口，无需为每个融合算子再注册 OOT。

### 为什么不用 Torch Pass 做融合

在 [torch.compile 编译流程](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/compilation.py#L742-L747)中，融合 Pass 依赖子图匹配。模型结构、量化和分片差异使规则难以复用。vLLM 升级后，匹配可能失效而输出仍然正确。直接编写融合前向逻辑可同时覆盖 Eager 和编译模式。

![既有模型和仓外模型共享通用适配器，仓外模型也能直接调用融合算子](figures/tileops-routes.svg)

### 通用算子适配的三类注册入口

[OOT 注册表](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/custom_op.py#L83-L100)按原类名查找实现。同一进程中，27B 与 Flash-Next 共用的 GDN 层只注册一个适配器。Flash-Next 专属融合由自定义模型直接调用。

| 接入点 | 注册示例 | 替换范围 |
|---|---|---|
| CustomOp | [`@SiluAndMul.register_oot`](../tileops_vllm/adapters/activation.py#L29) | 替换门控激活的前向计算 |
| PluggableLayer | [`@RowParallelLinear.register_oot`](../tileops_vllm/adapters/linear.py#L119) | 只替换层内矩阵乘法，保留权重加载和并行逻辑 |
| Attention Backend | [`register_backend(AttentionBackendEnum.CUSTOM, …)`](../tileops_vllm/__init__.py#L28-L37) | 替换分页 GQA 读取与计算，保留原生 KV 写入 |

<a id="general"></a>

## 3. 通用适配的目录与注册

![适配包按通用适配器和模型策略分目录](figures/tileops-package.svg)

vLLM 通过 [pyproject.toml](../pyproject.toml#L12-L13) 中的入口加载适配包。模型子类在显式选择后由 vLLM 延迟加载。

```toml
[project.entry-points."vllm.general_plugins"]
tileops = "tileops_vllm:register"
```

### 算子和层的 OOT 注册

[官方 OOT 示例](https://docs.vllm.ai/en/v0.35.0/design/custom_op/#register-a-new-customop-in-oot-device-plugins)使用设备插件的 `forward_oot`。本包保留 CUDA 平台，覆盖 `forward_cuda`。下例的宽度 34816 是 27B 实验限制，通用版本按算子能力判断。

```python
from functools import cache
from tileops.elementwise import SiLUAndMulFwdOp

@cache
def activation():
    return SiLUAndMulFwdOp()

@SiluAndMul.register_oot
class TileSilu(runtime.QwenRoutes, SiluAndMul):
    def forward_cuda(self, x):
        if not (self._candidate and self._tile_enabled("silu")
                and eligible(x) and x.ndim == 2 and x.size(-1) == 34816):
            return super().forward_cuda(x)
        return activation()(x)

@MergedColumnParallelLinear.register_oot
class TileMerged(_LinearMixin, MergedColumnParallelLinear):
    pass
```

<a id="attention-explicit"></a>

### 分页 GQA 显式指定后端

[插件](../tileops_vllm/__init__.py#L28-L37)仅在 `CUSTOM` 空闲时注册，保留 `FLASH_ATTN` 作为原生对照。vLLM 写入 KV，[TileAttention](../tileops_vllm/adapters/attention.py) 按原页表读取，回退只重走读取。27B 文本验证使用 `qwen27-text` 配置，并向 `LLM` 传入 `attention_config={"backend": "CUSTOM"}`。

```python
if not AttentionBackendEnum.CUSTOM.is_overridden():
    register_backend(AttentionBackendEnum.CUSTOM,
                     "tileops_vllm.adapters.attention.TileAttentionBackend")
```

<a id="model"></a>

## 4. 模型插件示例

### Qwen3.8-27B

[单卡实现](../examples/qwen27/README.md)通过 `model_class_overrides=qwen27_overrides()` 选择 27B 子类。它保留 vLLM 的解码层和权重加载，只在 MLP 输入达到 2048 行时尝试把 Gate/Up 投影与门控激活合并。短输入和常规解码仍走已注册的算子。对照时分别启动原生、仅 OOT、OOT 加模型融合三个进程。

模型注册保留引擎调度和缓存管理。CUDA [PDL](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html) 由相邻内核的启动和同步决定。例如 H200 上 FlashInfer 的 Gemma RMSNorm 默认允许 PDL。替换下游 GEMM 后，能否提前启动仍取决于该 GEMM 的实现。

### Flash-Next

Flash-Next 的 [DecoderLayer](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen4_exp/nvidia/model.py#L199-L245) 直接继承 `nn.Module`，没有 Layer OOT 入口。模型子类沿用原生解码层，只在首层和 PLE 层替换单独调用的四路残差混合。普通层继续合并上一步的残差并执行下一次混合。

![Flash-Next 的模型注册、解码层分支、残差消费和原生组件复用](figures/tileops-flash-next.svg)

### 保留原架构名，显式选择模型实现

vLLM 按架构名识别 PLE 和混合缓存。这里保留 `Qwen4ExpForConditionalGeneration`，由 [model_class_overrides](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/model.py#L1250-L1278) 在引擎和 Worker 中调用 [ModelRegistry.register_model](https://docs.vllm.ai/en/v0.35.0/contributing/model/registration/#out-of-tree-models)。该选项供开发验证使用，覆盖在进程内有效。原生对照单独启动。

```python
from vllm import LLM
from tileops_vllm.models import flash_next_overrides

llm = LLM(
    model="/path/to/Qwen3.8-Flash-Next",
    model_class_overrides=flash_next_overrides(),
    language_model_only=True, tensor_parallel_size=2, enforce_eager=True,
    engram_config={"disk_offload": True},
    max_model_len=512, max_num_seqs=1, gpu_memory_utilization=0.95,
)
```

[模型子类](../tileops_vllm/models/qwen3_8_flash_next/model.py) 沿用 vLLM 权重加载器。[混合层](../tileops_vllm/models/qwen3_8_flash_next/layers.py) 只预缩放低秩投影权重。注入 logits 在 vLLM 合并残差时除以 4。GDN、QSA、MoE 和跨层残差传递保持原生。

<a id="tests"></a>

### 验证进度

27B 的算子级 `qwen27-text` 配置在 H200 多进程复测中，8 条对话的输出 token 均与原生一致。此前[全开实验](QWEN_REVIEW.md)有 1 条续诗分歧。Flash-Next 的验证范围与限制见[模型接入记录](FLASH_NEXT.md)。

### 示例实现

[superAngGao/tileops-vllm · experiment/flash-next-model](https://github.com/superAngGao/tileops-vllm/tree/experiment/flash-next-model)
