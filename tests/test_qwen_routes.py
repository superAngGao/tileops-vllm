"""Exercise dispatch with vLLM's actual OOT registry and lightweight tensor stand-ins."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tileops_vllm import runtime


class RouteTest(unittest.TestCase):
    def test_profile_is_instance_local(self):
        first, other = (object.__new__(runtime.QwenRoutes) for _ in range(2))
        first._tile_profile = runtime.TEXT_GROUPS
        self.assertTrue(first._tile_enabled("head"))
        self.assertFalse(other._tile_enabled("head"))


@unittest.skipUnless(find_spec("torch") and find_spec("vllm"), "requires torch and vLLM")
class QwenTest(unittest.TestCase):
    def setUp(self):
        import torch
        import vllm.config
        from tileops_vllm.adapters import linear as ad

        self.t, self.ad = torch, ad
        self.cfg = SimpleNamespace(
            lora_config=None,
            speculative_config=None,
            additional_config={"tileops_profile": "qwen27-text"},
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(num_hidden_layers=64)),
        )
        for mod in [ad, vllm.config]:
            self.enterContext(
                patch.object(mod, "get_current_vllm_config_or_none", return_value=self.cfg)
            )
        self.enterContext(patch.object(ad, "supported", return_value=True))
        self.enterContext(patch("tileops_vllm.compat.supported", return_value=True))
        self.enterContext(torch.no_grad())
        self.gemm = self.enterContext(patch.object(ad, "gemm")).return_value

    def tensor(self, shape):
        t = Mock(shape=shape, ndim=len(shape), is_cuda=True, dtype=self.t.bfloat16, device="cuda:0")
        t.is_contiguous.return_value = True
        t.size.side_effect = lambda i: shape[i]
        return t

    def linear(self, head=False, width=34816):
        ad = self.ad
        cls = ad.ParallelLMHead if head else ad.MergedColumnParallelLinear
        native = Mock()

        def init(m):
            self.t.nn.Module.__init__(m)
            m.tp_size = 1
            m.weight = self.tensor((248320 if head else width, 5120))
            m.quant_method = object.__new__(
                ad.UnquantizedEmbeddingMethod if head else ad.UnquantizedLinearMethod
            )
            m.quant_method.apply = native
            m.num_embeddings = m.org_vocab_size = 248320
            m.has_bias = False

        with patch.object(cls, "__init__", init):
            return cls(), native

    def test_gate_up_and_head_use_current_weights(self):
        x = self.tensor((4, 5120))
        for head in (False, True):
            layer, native = self.linear(head)
            for _ in range(2):
                layer.weight = self.tensor(layer.weight.shape)
                y = layer.quant_method.apply(layer, x)
                self.assertIs(y, self.gemm.return_value)
                self.gemm.assert_called_with(x, layer.weight.detach.return_value)
            native.assert_not_called()
            self.assertIs(layer.quant_method.apply(layer, x, bias=object()), native.return_value)
            with self.t.enable_grad():
                self.assertIs(layer.quant_method.apply(layer, x), native.return_value)

    def test_fallback(self):
        x = self.tensor((1, 5120))
        for m, native in (self.linear(width=96), self.linear(head=True)):
            x.is_contiguous.return_value = False
            self.assertIs(m.quant_method.apply(m, x), native.return_value)
        x.is_contiguous.return_value = True
        for field in ("lora_config", "speculative_config"):
            with patch.object(self.cfg, field, object()):
                m, native = self.linear()
                self.assertIs(m.quant_method.apply(m, x), native.return_value)
        self.cfg.additional_config = {}
        m, native = self.linear(head=True)
        self.assertIs(m.quant_method.apply(m, x), native.return_value)
        self.gemm.assert_not_called()
