# TileOPs 接入 vLLM 的技术路线

<a id="requirements"></a>

## 1. 接入目标与 vLLM 扩展入口

1. **安装后自动注册。** 安装 vLLM、TileOPs 和适配包后，vLLM 启动时加载插件，无需设置 `TILEOPS=1`。分页注意力由用户显式选择后端。
2. **兼容已有模型。** 保留原模型名、checkpoint 和调用方式。满足设备、精度和布局要求的计算使用 TileOPs，其余调用沿用原实现。
3. **保留 vLLM 的资源管理。** 请求调度、KV Cache 和递推状态仍由 vLLM 管理，TileOPs 按引擎提供的映射读写。
4. **支持模型结构调整。** 允许重组模型的前向计算，融合跨模块的算子。
5. **以 PyTorch 自定义算子接入。** TileOPs 算子应能进入 FX 计算图，支持子图匹配、替换和算子融合。

<a id="libraries"></a>

### 其他算子库的接入方式

[FlashAttention 和 FlashInfer](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/platforms/cuda.py#L154-L179) 的适配和后端选择逻辑由 vLLM 主仓维护。FlagGems 与 TileOPs 都通过仓外插件接入，区别在于插件承担的职责。

**FlagOS 插件**[提供两个入口](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/pyproject.toml#L36-L40)。在常规加速器上，[Platform Plugin](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/platform.py#L363-L369) 负责[选择注意力后端](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/platform.py#L494-L534)并指定 [WorkerFL](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/worker/worker.py#L261-L302)。WorkerFL 注册 OOT 算子，还可按配置启用 [FlagGems](https://github.com/flagos-ai/FlagGems/blob/c6ad696e28d058abe579d70002e5beaddc241583/src/flag_gems/runtime/op_registrar.py#L264-L300) 替换部分 ATen 实现。[General Plugin](https://github.com/flagos-ai/vllm-plugin-FL/blob/7f0e595a1918f72e1692ce3c4c66e93786bf5c68/vllm_fl/__init__.py#L247-L317) 负责注册模型和配置。

<a id="hooks"></a>

### vLLM 如何调用仓外实现

**TileOPs 采用轻量接入。** 适配包只替换选定的计算，沿用 vLLM 的原生 Worker、编译策略和 KV Cache 管理。TileOPs 内部按设备选择内核，无需定制 vLLM 平台。

**启动时集中注册。** vLLM 通过 [General Plugin](https://docs.vllm.ai/en/v0.35.0/design/plugin_system/) 发现[通用包入口](../pyproject.toml#L12-L13)，在构造模型前调用 [`tileops_vllm.register()`](../tileops_vllm/__init__.py#L7-L37)。适配包注册算子、层和注意力后端，保留原生 ATen 实现。

**构造模型时选择算子与层。** [CustomOp.register_oot](https://docs.vllm.ai/en/v0.35.0/design/custom_op/#register-a-new-customop-in-oot-device-plugins) 和 [PluggableLayer.register_oot](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/custom_op.py#L32-L100) 按原类名注册子类。例如，模型仍调用 `SiluAndMul()`，vLLM 构造 `TileSilu`。执行时，适配器按输入条件调用 TileOPs 或回退到原生实现。

**线性层与注意力。** [register_linear_kernel](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/kernels/linear/__init__.py#L1438-L1494) 面向量化或混合精度内核。27B 的 BF16 投影通过层级 OOT 接入。分页 GQA 通过 [register_backend](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/registry.py#L360-L424) 注册，用户显式选择 `CUSTOM`。vLLM 分配并写入 KV Cache，TileOPs 按原页表读取和计算。

**按需启用模型融合。** [27B 示例](https://github.com/superAngGao/tileops-vllm/blob/backend/nvidia/examples/qwen27/generate.py#L18-L25)通过 `model_class_overrides` 指定模型子类。vLLM 调用 [ModelRegistry.register_model](https://docs.vllm.ai/en/v0.35.0/contributing/model/registration/#out-of-tree-models) 注册该类。启用融合后，vLLM 仍按[原生 CUDA 平台配置](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/platforms/cuda.py#L372-L373)选择 Worker，模型子类只调整 MLP 前向计算。

<a id="design"></a>

## 2. 通用算子适配与后端融合策略

**同一算子可以跨设备共享接口，融合范围由后端决定。** 例如，Gate/Up 投影和 SiLU 乘法可以分两次执行，也可以合并。哪种更快取决于设备和输入规模。TileOPs 在给定算子内选择内核，后端团队决定何时把多个调用改成一次调用。

PyTorch 注册让编译器在 FX 图中表示 TileOPs 调用。vLLM 的 OOT 注册把原组件的调用转给适配器。两者都不会自动生成融合规则。

### Fusion Pass 与模型级融合的适用范围

**Fusion Pass 用于编译图中可识别的局部计算。** 后端定义匹配模式、适用条件和替换函数。多个模型只要产生相同子图，就能复用同一条规则。量化、分片或图切分可能改变匹配结果，升级时要检查规则是否命中。

**ModelRegistry 用于需要显式安排前向的计算。** 当融合涉及跨层状态、权重重组，或目标路径按 Eager 执行时，模型子类可以直接调用融合算子。未改动的组件继续复用通用适配器。可编译的模型也能在局部使用 Pass。

![当前两条调用路径共用适配器，模型子类可以直接调用融合算子](figures/tileops-routes.svg)

### 通用适配的三类注册入口

vLLM 的 [OOT 注册表](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/custom_op.py#L83-L100) 按原类名查找实现。相同组件共用一个适配器，模型专属逻辑留在模型实现中。

| 接入点 | 注册示例 | 替换范围 |
|---|---|---|
| CustomOp | [`@SiluAndMul.register_oot`](../tileops_vllm/adapters/activation.py#L29) | 替换门控激活的前向计算 |
| PluggableLayer | [`@RowParallelLinear.register_oot`](../tileops_vllm/adapters/linear.py#L119) | 只替换层内矩阵乘法，保留权重加载和并行逻辑 |
| Attention Backend | [`register_backend(AttentionBackendEnum.CUSTOM, …)`](../tileops_vllm/__init__.py#L28-L37) | 替换分页 GQA 读取与计算，保留原生 KV 写入 |

<a id="general"></a>

## 3. 通用适配的目录与注册

![适配包目录节选](figures/tileops-package.svg)

只有通用包[声明插件入口](../pyproject.toml#L12-L13)。显式选择模型后，vLLM 才会加载 NV 包的 [27B 子类](https://github.com/superAngGao/tileops-vllm/blob/backend/nvidia/tileops_vllm_nv/models/qwen3_8/model.py)。

```toml
[project.entry-points."vllm.general_plugins"]
tileops = "tileops_vllm:register"
```

### 算子和层的 OOT 注册

[官方 OOT 示例](https://docs.vllm.ai/en/v0.35.0/design/custom_op/#register-a-new-customop-in-oot-device-plugins)使用设备插件的 `forward_oot`。本包保留 CUDA 平台，覆盖 `forward_cuda`。以下节选展示注册方式。27B 文本配置默认沿用原生激活。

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

## 4. 模型插件示例 · Qwen3.8-27B

### 模型插件改动了什么

vLLM 的 [27B NVIDIA 实现](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen3_5/__init__.py#L3-L25)在本例配置下[关闭图编译](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/vllm.py#L932-L955)。为在预填充阶段融合投影与激活，[模型子类](https://github.com/superAngGao/tileops-vllm/blob/backend/nvidia/tileops_vllm_nv/models/qwen3_8/model.py)先构造原模型，再替换 64 个解码层中符合条件的 MLP。注意力、GDN、KV Cache 管理和权重加载沿用 vLLM。

![27B 中原始 MLP 与融合 MLP 的执行路径](figures/tileops-qwen27.svg)

[融合分支](https://github.com/superAngGao/tileops-vllm/blob/backend/nvidia/tileops_vllm_nv/models/qwen3_8/layers.py)直接使用 Gate/Up 权重。一次调用完成投影和 SiLU 门控乘法，省去两步间宽度为 34816 的中间张量。两条路径都将宽度为 17408 的结果交给原 Down 投影。

### 如何选择与回退

安装两个包后，默认仍使用内置模型。[生成脚本](https://github.com/superAngGao/tileops-vllm/blob/backend/nvidia/examples/qwen27/generate.py)在启用 `--model-plugin` 时添加下列映射。vLLM 通过 [ModelRegistry](https://docs.vllm.ai/en/v0.35.0/contributing/model/registration/#out-of-tree-models) 注册同名架构 `Qwen3_5ForConditionalGeneration`，无需修改 checkpoint。

```python
from vllm import LLM
from tileops_vllm_nv.models import qwen27_overrides

# options 沿用两组相同的模型路径、精度和调度参数
options["attention_config"] = {"backend": "CUSTOM"}
options["additional_config"] = {
    "tileops_profile": "qwen27-text", "gdn_prefill_backend": "triton"
}
if args.model_plugin:
    options["model_class_overrides"] = qwen27_overrides()
llm = LLM(**options)
```

融合阈值按单次进入 MLP 的行数计算。4096 个 token 若分成四次、每次 1024 行，仍走原 MLP。常规解码也走原 MLP，通用算子适配继续生效。

<a id="tests"></a>

### 如何确认融合命中

在相同配置下分别运行原生、仅算子适配和叠加模型融合三组[对照](https://github.com/superAngGao/tileops-vllm/blob/backend/nvidia/examples/qwen27/README.md)。预热后比较 `tile27_calls` 的增量。单请求、单次调度 2048 行时，预期命中 64 次，512 行时为 0。

拆分前的 H200 测试共 15 条请求，算子路径有 10 条、模型路径有 13 条与原生逐 token 一致。分歧集中在长输入。

<a id="plan"></a>

## 5. 仓库分工与接入计划

**通用算子适配迁入 TileOPs 主仓。各硬件后端负责 FX 图改写和模型级适配，其中 NVIDIA（NV）后端由 TileOPs 主仓维护。** 目前两个包已在 `tileops-vllm` 中分支维护。通用包仍保留 SM90 运行检查，尚未验证其他硬件。

### 代码归属

| 维护位置 | 负责内容 | 以 27B 为例 |
|---|---|---|
| 主仓 · 通用适配 | vLLM 插件入口、算子与层的 OOT 映射、通用注意力接口、兼容性检查及回退 | 线性层复用原权重，分页注意力按 vLLM 页表读取 |
| 主仓 · NV 后端 | NVIDIA 专属的 FX 匹配和替换规则、模型前向、融合内核与性能验证 | H200 上按输入行数选择 Gate/Up 与激活融合 |
| 其他硬件后端仓库 | 复用通用适配，自行维护设备相关的 FX 规则、模型实现和专属内核 | 按本设备实测选择融合范围、阈值和执行路径 |

### 第一步　将通用适配迁入主仓

先迁移两条路径共用的注册与回退逻辑。通用层检查输入、输出和状态约定，vLLM 继续管理调度、KV Cache 和递推状态。主仓中的 NV 后端单独处理 SM90 检查、设备特有的布局和性能阈值。

例如，线性层适配器可以在所有后端复用 vLLM 的权重加载器。H200 示例中 MLP 输入达到 2048 行才尝试融合，这个阈值只适用于已验证的 NV 路径。其他后端可独立选择阈值，也可以保留分步计算。

### 第二步　由后端选择融合方式

NV 后端先保留已验证的 27B 模型子类。对能进入编译图的计算，各后端可以用 [Fusion Pass](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/compilation.py#L742-L747) 匹配并替换局部子图。需要改写状态传递或覆盖 Eager 时，用模型子类组织前向。跨硬件语义一致的融合算子可以共享公共接口。

[FX 实验](https://github.com/superAngGao/tileops-vllm/blob/backend/nvidia/ops/FX.md)中，普通和融合 GEMM 共用一个节点名称。主仓可补充只读的算子语义查询接口，向后端提供激活配置等信息。各后端据此判断能否融合，并负责持有算子实例。

### 第三步　分别验证通用适配与后端收益

在同一设备上用相同输入依次运行三组对照。原生 vLLM 与通用适配组比较，核对输出、缓存更新和回退。再与叠加后端优化的版本比较，单独测量融合收益。

后端测试应记录规则命中次数和实际内核，分别报告首次编译开销、预热后的首 token 延迟和解码吞吐。27B 下一步先定位长输入下首次出现分歧的 token，再检查对应层的数值差异。

[通用算子适配分支](https://github.com/superAngGao/tileops-vllm/tree/integration/operators)　·　[NV 后端分支](https://github.com/superAngGao/tileops-vllm/tree/backend/nvidia)　·　[27B 对照脚本](https://github.com/superAngGao/tileops-vllm/blob/backend/nvidia/bench/qwen27_model.py)
