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
        with patch.object(runtime, "active", {"gemm"}):
            self.assertTrue(first._tile_enabled("head"))
            self.assertFalse(first._tile_enabled("gated"))
            self.assertFalse(first._tile_enabled("silu"))
            self.assertFalse(first._tile_enabled("ba"))
            self.assertFalse(other._tile_enabled("head"))
            self.assertTrue(other._tile_enabled("gemm"))


@unittest.skipUnless(find_spec("torch") and find_spec("vllm"), "requires torch and vLLM")
class QwenTest(unittest.TestCase):
    def setUp(self):
        import torch
        import vllm.config
        from tileops_vllm.adapters import gdn, linear as ad, vision

        self.gdn = gdn

        self.t, self.ad, self.vision = torch, ad, vision
        self.cfg = SimpleNamespace(
            lora_config=None,
            speculative_config=None,
            additional_config={"tileops_profile": "qwen27"},
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(num_hidden_layers=64)),
        )
        for mod in [ad, vllm.config]:
            self.enterContext(
                patch.object(mod, "get_current_vllm_config_or_none", return_value=self.cfg)
            )
        self.enterContext(patch.object(ad, "supported", return_value=True))
        self.enterContext(patch("tileops_vllm.compat.supported", return_value=True))
        self.enterContext(patch.object(runtime, "active", set()))
        self.enterContext(torch.no_grad())
        self.gemm = self.enterContext(patch.object(ad, "gemm")).return_value

    def tensor(self, shape):
        t = Mock(shape=shape, ndim=len(shape), is_cuda=True, dtype=self.t.bfloat16, device="cuda:0")
        t.is_contiguous.return_value = True
        t.size.side_effect = lambda i: shape[i]
        return t

    def linear(self, head=False, prefix="model.layers.0.linear_attn.in_proj_ba"):
        ad = self.ad
        cls = ad.ParallelLMHead if head else ad.MergedColumnParallelLinear
        native = Mock()

        def init(m):
            self.t.nn.Module.__init__(m)
            m.tp_size = 1
            m.prefix = prefix
            m.weight = self.tensor((248320 if head else 96, 5120))
            m.quant_method = object.__new__(
                ad.UnquantizedEmbeddingMethod if head else ad.UnquantizedLinearMethod
            )
            m.quant_method.apply = native
            m.num_embeddings = m.org_vocab_size = 248320
            m.has_bias = False

        with patch.object(cls, "__init__", init):
            return cls(), native

    def test_ba_and_head_use_current_weights(self):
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
        for m, native in (self.linear(prefix="other"), self.linear(head=True)):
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

    def test_gated_projection_keeps_native_alias(self):
        ad = self.ad
        x = self.tensor((4, 6144))
        z = self.tensor(x.shape)
        z.stride.return_value = 1
        method = object.__new__(ad.UnquantizedLinearMethod)
        args = dict(
            x=x,
            out=x,
            z=z,
            weight=self.tensor((128,)),
            eps=1e-6,
            out_proj=SimpleNamespace(quant_method=method),
            num_v_heads=48,
            head_v_dim=128,
            norm_before_gate=True,
            activation="silu",
        )
        native = Mock()
        x.copy_.return_value = x
        with patch("tileops_vllm.adapters.norm.gated_norm") as op:
            self.assertIs(self.gdn._gated_projection(native, runtime.ALL_GROUPS, **args), x)
            x.copy_.assert_called_once_with(op.return_value.return_value.view_as.return_value)
            z.contiguous.assert_not_called()
            native.assert_not_called()
            for profile, changes in [
                (False, {}),
                (True, {"activation": "sigmoid"}),
                (True, {"out": self.tensor(x.shape)}),
                (True, {"out_proj": SimpleNamespace(quant_method=object())}),
                (True, {"norm_before_gate": False}),
            ]:
                groups = runtime.ALL_GROUPS if profile else runtime.TEXT_GROUPS
                result = self.gdn._gated_projection(native, groups, **{**args, **changes})
                self.assertIs(result, native.return_value)
            x.copy_.assert_called_once()

    def test_vision_offsets_and_strided_value(self):
        v = self.vision
        layer = object.__new__(v.TileVisionAttention)
        self.t.nn.Module.__init__(layer)
        layer._tile_profile = runtime.ALL_GROUPS
        layer._tile_vision = True
        layer.scale = 72**-0.5
        q, k, value = [self.tensor((1, 544, 16, 72)) for _ in range(3)]
        for t in (q, k, value):
            t.__getitem__ = Mock(return_value=object())
        value.stride.return_value = (3456, 3456, 72, 1)
        offsets = self.tensor((3,))
        offsets.numel.return_value = 3
        offsets.dtype = self.t.int32
        with (
            patch.object(v, "varlen") as op,
            patch.object(v.MMEncoderAttention, "forward_cuda") as native,
            patch.object(self.t.cuda, "is_current_stream_capturing", return_value=False),
        ):
            layer.forward_cuda(q, k, value, offsets)
            op.assert_called_once_with(layer.scale)
            op.return_value.assert_called_once_with(q[0], k[0], value[0], offsets, offsets)
            value.contiguous.assert_not_called()
            for bad in (None, self.tensor((3,))):
                self.assertIs(layer.forward_cuda(q, k, value, bad), native.return_value)
            self.assertEqual(native.call_count, 2)
