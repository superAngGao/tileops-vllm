"""Explicit selection and native checkpoint compatibility for the dense 27B MLP."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tileops_vllm_nv.models import qwen27_overrides


class SelectionTest(unittest.TestCase):
    @patch("tileops_vllm_nv.models.version", return_value="0.35.0+cu132")
    def test_key(self, _):
        self.assertEqual(
            qwen27_overrides(),
            {
                "Qwen3_5ForConditionalGeneration": "tileops_vllm_nv.models.qwen3_8.model:TileOpsQwen27ForConditionalGeneration"
            },
        )

    @patch("tileops_vllm_nv.models.version", return_value="0.34.0")
    def test_incompatible(self, _):
        with self.assertRaisesRegex(RuntimeError, "0.35.0"):
            qwen27_overrides()


@unittest.skipUnless(find_spec("torch") and find_spec("vllm"), "requires torch and vLLM")
class MLPTest(unittest.TestCase):
    def setUp(self):
        import torch
        from tileops_vllm_nv.models.qwen3_8 import layers, model

        self.t, self.layers, self.model = torch, layers, model
        original = torch.nn.Module()
        original.gate_up_proj = torch.nn.Linear(
            5120, 34816, bias=False, device="meta", dtype=torch.bfloat16
        )
        original.gate_up_proj.tp_size = 1
        original.down_proj = torch.nn.Linear(
            17408, 5120, bias=False, device="meta", dtype=torch.bfloat16
        )
        for proj in (original.gate_up_proj, original.down_proj):
            proj.quant_method = layers.UnquantizedLinearMethod.__new__(
                layers.UnquantizedLinearMethod
            )
        original.act_fn = torch.nn.Identity()
        original.expert_gate = None
        self.original = original.eval()
        self.mlp = layers.TileQwen27MLP(original)

    def test_identity(self):
        self.assertIsInstance(self.mlp, self.layers.Qwen3MoeMLP)
        self.assertFalse(self.mlp.training)
        self.assertEqual(self.original.state_dict().keys(), self.mlp.state_dict().keys())
        for name, param in self.original.named_parameters():
            self.assertIs(self.mlp.get_parameter(name), param)

    def test_forward_and_fallback(self):
        t, layers, mlp = self.t, self.layers, self.mlp
        x = Mock(spec=t.Tensor, ndim=2, is_cuda=True, dtype=t.bfloat16, device=t.device("meta"))
        x.is_contiguous.return_value = True
        with (
            patch.object(layers.Qwen3MoeMLP, "forward") as native,
            patch.object(layers, "gate_up") as op,
            patch.object(mlp.down_proj, "forward", return_value=("out", None)) as down,
            t.inference_mode(),
        ):
            for rows in (1, 512, 2047):
                x.shape = (rows, 5120)
                self.assertIs(mlp(x), native.return_value)
            x.shape = (2048, 5120)
            self.assertEqual(mlp(x), "out")
            down.assert_called_once_with(op.return_value.return_value)
            for obj, attr, val in (
                (x, "dtype", t.float16),
                (x, "is_cuda", False),
                (mlp.gate_up_proj, "tp_size", 2),
                (mlp.gate_up_proj, "quant_method", None),
            ):
                with patch.object(obj, attr, val):
                    self.assertIs(mlp(x), native.return_value)
            op.return_value.assert_called_once()
            self.assertEqual(mlp.tile_calls, 1)

    def test_model_guard(self):
        text = SimpleNamespace(num_hidden_layers=64, intermediate_size=17408, hidden_act="silu")
        mc = SimpleNamespace(
            hf_text_config=text, multimodal_config=SimpleNamespace(language_model_only=True)
        )
        cfg = SimpleNamespace(model_config=mc, lora_config=None, speculative_config=None)
        with patch.object(self.model, "supported", return_value=True):
            self.assertTrue(self.model.matches_27b(cfg))
            for obj, attr, val in (
                (cfg, "lora_config", object()),
                (cfg, "speculative_config", object()),
                (text, "num_hidden_layers", 32),
                (mc.multimodal_config, "language_model_only", False),
            ):
                with patch.object(obj, attr, val):
                    self.assertFalse(self.model.matches_27b(cfg))
