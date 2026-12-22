# Qwen3.8-27B 接入 vLLM

同一份权重、同一个生成脚本，两种接入方式。**算子路径**保留 vLLM 内置模型，用 TileOPs 替换符合条件的计算。**模型路径**复用这些适配器，再把长预填充中的 Gate/Up 投影与 SiLU 乘法合并到一次 TileOPs 调用。

| | 算子路径 | 模型路径 |
|---|---|---|
| 模型类 | vLLM 内置 `Qwen3_5ForConditionalGeneration` | [继承内置模型的 27B 子类](tileops_vllm/models/qwen3_8/model.py) |
| 通用接入 | [CustomOp、PluggableLayer、Attention Backend](tileops_vllm/adapters) | 共用左侧适配器 |
| MLP | Gate/Up 投影 → 激活 → Down 投影 | 合格输入达到 2048 行时，改用 [Gate/Up + 激活](tileops_vllm/models/qwen3_8/layers.py) → 原 Down 投影 |
| 常规单步解码 | vLLM 调度、解码 CUDA Graph | 同算子路径 |

两条路径都由 vLLM 加载权重，管理请求、KV Cache 和 GDN 状态。TileOPs 负责内核选择。详见[注册与调用关系](ops/INTEGRATION.md)。

## 运行

验证环境为 Linux、Python 3.12、setuptools ≥ 68、vLLM 0.35.0、兼容的 TileOPs、单张 H200、BF16 纯文本。请先安装 vLLM 和 [TileOPs](https://github.com/tile-ai/TileOPs)。本包只提供接入代码，部分 GDN 和卷积优化需要[对应的 TileOPs 能力](examples/qwen27/README.md)。

```bash
git clone --single-branch --branch example/qwen3.8-27b https://github.com/superAngGao/tileops-vllm.git
cd tileops-vllm
python -m pip install --no-build-isolation --no-deps .
MODEL=/path/to/Qwen3.8-27B

# 1. 内置模型 + 通用适配器
python examples/qwen27/generate.py "$MODEL"

# 2. 相同适配器 + 27B 模型子类
python examples/qwen27/generate.py "$MODEL" --model-plugin
```

默认短提示用于验证生成，两次都走普通 MLP。要检查融合是否命中，使用[固定长度对照](examples/qwen27/README.md#check)。模型覆盖会在进程内生效，两个命令应分别运行。

## 从哪里读代码

```text
examples/qwen27/generate.py      两条路径共用的调用入口
tileops_vllm/
├── __init__.py                  General Plugin，注册 OOT 和 CUSTOM 后端
├── adapters/                    两条路径共用的适配器
│   ├── embedding.py             词表查找
│   ├── linear.py                MLP、注意力投影和 LM Head
│   ├── gdn.py                   GDN 预填充、单步递推和卷积更新
│   └── attention.py             分页 GQA 读取
├── compat.py                    环境检查
├── runtime.py                   实例配置
└── models/
    ├── __init__.py              架构名到模型子类的映射
    └── qwen3_8/
        ├── model.py             在原解码层中替换 MLP
        └── layers.py            融合条件和原生回退
bench/qwen27_model.py            原生、算子、模型三组对照
```

本分支面向接入验证。此前长输入测试中出现过贪心生成分歧，尚未证明与原生逐 token 一致。[验证条件与已知差异](examples/qwen27/README.md)
