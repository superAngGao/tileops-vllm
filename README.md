# TileOPs for vLLM · NVIDIA 后端

本分支维护 NVIDIA 的模型级融合和设备相关的选择条件。依赖[通用适配包](https://github.com/superAngGao/tileops-vllm/blob/integration/operators/README.md)。只有通用包声明 `vllm.general_plugins` 入口。两个包可以安装在同一个环境里，NV 包不覆盖 OOT 注册或 vLLM 原生平台。

## 从源码安装

使用 Python 3.12、vLLM 0.35.0、兼容的 TileOPs 和 setuptools ≥ 68。建议使用独立环境。以下命令在两个不同目录检出源码。

```bash
git clone -b integration/operators --single-branch https://github.com/superAngGao/tileops-vllm.git operators
git clone -b backend/nvidia --single-branch https://github.com/superAngGao/tileops-vllm.git nvidia
python -m pip install --no-deps --no-build-isolation ./operators ./nvidia
cd nvidia
```

## Qwen3.8-27B

```bash
python examples/qwen27/generate.py /path/to/Qwen3.8-27B
python examples/qwen27/generate.py /path/to/Qwen3.8-27B "$(cat long_prompt.txt)" --model-plugin
```

两条命令使用相同的调度参数。第一条保留 vLLM 内置模型，第二条显式传入 [qwen27_overrides()](tileops_vllm_nv/models/__init__.py)，仅在满足条件时用 [TileQwen27MLP](tileops_vllm_nv/models/qwen3_8/layers.py) 融合 Gate/Up 投影和 SiLU 乘法。单次调度不足 2048 行时，仍执行原有 MLP 并复用通用适配。短提示可以检查加载，不能证明融合命中。详见[验证方法](examples/qwen27/README.md)。

## 维护范围

- `tileops_vllm_nv/models/` 放模型子类、权重处理与融合策略。模型选择由调用方显式传入，不注册第二个通用插件。
- `bench/` 和 `tests/` 检查模型映射、权重复用、命中及回退。安装两个包后执行 `python -m unittest discover -s tests`。
- [FX 实验](ops/FX.md)记录可编译图的子图匹配与改写。当前版本没有安装 vLLM Fusion Pass。
- [技术路线与仓库分工](https://github.com/superAngGao/tileops-vllm/blob/integration/operators/ops/INTEGRATION.md)由通用适配分支维护。

[其他模型的实验记录](ops/FLASH_NEXT.md)单独维护。
