"""Test the TP1 lookup boundary without allocating a full vocabulary table."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("torch") and find_spec("vllm"), "requires torch and vLLM")
class EmbeddingTest(unittest.TestCase):
    def setUp(self):
        import torch
        from tileops_vllm.adapters import embedding as ad

        self.ad = ad
        self.t = torch
        self.cfg = SimpleNamespace(
            lora_config=None,
            speculative_config=None,
            model_config=SimpleNamespace(multimodal_config=None),
        )
        self.enterContext(
            patch.object(ad, "get_current_vllm_config_or_none", return_value=self.cfg)
        )
        self.enterContext(patch.object(ad, "supported", return_value=True))
        self.enterContext(patch.object(ad.runtime, "active", {"embedding"}))
        self.enterContext(patch.object(ad.runtime, "checking", False))
        self.enterContext(patch.object(ad.runtime, "probing", False))
        self.native = self.enterContext(patch.object(ad.VocabParallelEmbedding, "forward"))
        self.op = self.enterContext(patch.object(ad, "embedding")).return_value
        self.enterContext(torch.no_grad())
        self.ids = Mock(dtype=torch.int32, is_cuda=True, ndim=1, device="cuda:0")
        self.ids.numel.return_value = 4
        self.ids.is_contiguous.return_value = True
        self.layer = self.make_layer()

    def make_layer(self, tp=1):
        def init(layer):
            self.t.nn.Module.__init__(layer)
            layer.tp_size = tp
            layer.org_vocab_size = layer.num_embeddings = 248320
            layer.quant_method = self.ad.UnquantizedEmbeddingMethod()
            layer.weight = Mock(shape=(248320, 5120), dtype=self.t.bfloat16, device="cuda:0")
            layer.weight.is_contiguous.return_value = True

        with patch.object(self.ad.VocabParallelEmbedding, "__init__", init):
            return self.ad.VocabParallelEmbedding()

    def test_registered_lookup_preserves_ids_and_follows_weight_reload(self):
        self.assertIsInstance(self.layer, self.ad.TileVocabEmbedding)
        for _ in range(2):
            self.assertIs(self.layer.forward(self.ids), self.op.return_value)
            self.op.assert_called_with(self.ids, self.layer.weight.detach.return_value)
            self.layer.weight = self.make_layer().weight
        self.ids.long.assert_not_called()
        self.native.assert_not_called()

    def test_unsupported_configuration(self):
        self.make_layer(tp=2).forward(self.ids)
        self.cfg.model_config.multimodal_config = SimpleNamespace(language_model_only=False)
        self.make_layer().forward(self.ids)
        self.cfg.model_config.multimodal_config = None
        for field in ("lora_config", "speculative_config"):
            with patch.object(self.cfg, field, object()):
                self.make_layer().forward(self.ids)
        self.assertEqual(self.native.call_count, 4)
        self.op.assert_not_called()

    def test_native_fallback(self):
        layer = self.layer
        for obj, field, value in [
            (self.ad.runtime, "active", {"gemm"}),
            (layer, "quant_method", object()),
            (self.ids, "dtype", self.t.int64),
            (self.ids, "is_cuda", False),
            (self.ids, "ndim", 2),
            (self.ids, "numel", lambda: 0),
            (self.ids, "is_contiguous", lambda: False),
            (layer.weight, "shape", (256, 5120)),
            (layer.weight, "dtype", self.t.float16),
            (layer.weight, "device", "cuda:1"),
            (layer.weight, "is_contiguous", lambda: False),
        ]:
            with self.subTest(field=field), patch.object(obj, field, value):
                self.assertIs(layer.forward(self.ids), self.native.return_value)
                self.native.assert_called_with(self.ids)
        with self.t.enable_grad():
            self.assertIs(layer.forward(self.ids), self.native.return_value)
        self.op.assert_not_called()
