"""Model selection, checkpoint layout and the delayed HC hand-off."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tileops_vllm_nv.models import flash_next_overrides


class SelectionTest(unittest.TestCase):
    @patch("tileops_vllm_nv.models.version", return_value="0.35.0+cu132")
    def test_native_architecture_key(self, version):
        overrides = flash_next_overrides()
        self.assertEqual(list(overrides), ["Qwen4ExpForConditionalGeneration"])
        self.assertEqual(
            overrides["Qwen4ExpForConditionalGeneration"],
            "tileops_vllm_nv.models.qwen3_8_flash_next.model:TileOpsFlashNextForConditionalGeneration",
        )
        overrides.clear()
        self.assertTrue(flash_next_overrides())

    @patch("tileops_vllm_nv.models.version", return_value="0.34.0")
    def test_incompatible_version(self, version):
        with self.assertRaisesRegex(RuntimeError, "0.35.0"):
            flash_next_overrides()


@unittest.skipUnless(find_spec("torch") and find_spec("vllm"), "requires torch and vLLM")
class MixTest(unittest.TestCase):
    def setUp(self):
        import torch

        from tileops_vllm_nv.models.qwen3_8_flash_next import layers, model

        self.t, self.layers, self.model = torch, layers, model

    def test_pack_does_not_scale_injection_or_mutate_weight(self):
        t = self.t
        w = t.arange(16 * 8, dtype=t.bfloat16).view(16, 8)
        saved = w.clone()
        joint = self.layers.pack_joint(w, 8, 4)
        self.assertEqual(joint.shape, (12, 8))
        self.assertTrue(t.equal(joint[:8], w[:8] / 4))
        self.assertTrue(t.equal(joint[8:], w[8:12]))
        self.assertTrue(t.equal(saved, w))
        self.assertTrue(joint.is_contiguous())

    def test_pending_combine_and_fallback(self):
        t, layers = self.t, self.layers
        cls = layers.TileGatedResidual
        self.assertIs(cls.combine_and_mix, layers.GatedResidual.combine_and_mix)
        self.assertIs(cls.combine, layers.GatedResidual.combine)
        layer = cls.__new__(cls)
        t.nn.Module.__init__(layer)
        layer.hc_count, layer.hidden_size = 4, 16
        layer.hc_norm = SimpleNamespace(weight=t.ones(64))
        layer.input_mix_weight_up = SimpleNamespace(weight=t.ones(64, 8))
        layer._tile_joint = t.ones(12, 64)
        layer.tile_calls = 0
        x = t.zeros(1, 64, dtype=t.bfloat16)
        mix, injection = t.ones(1, 16), t.ones(1, 4)
        layer._tile_mix = Mock(return_value=(mix, injection))
        result = layer.mix(x)
        for value, ref in zip(result, (x, mix, injection), strict=True):
            self.assertIs(value, ref)
        self.assertEqual(layer._tile_mix.call_args.args[1].shape, (4, 16))
        with patch.object(layers.GatedResidual, "mix") as fallback:
            for arg in (x.expand(3, -1), x.float(), x.repeat(1, 2)[:, ::2]):
                self.assertIs(layer.mix(arg), fallback.return_value)
            layer._tile_joint = None
            layer.mix(x)
            self.assertEqual(fallback.call_count, 4)
        self.assertEqual(layer.tile_calls, 1)

    def test_model_guard(self):
        model, t = self.model, self.t
        text = SimpleNamespace(
            model_type="qwen4_exp_text", hidden_size=2560, hc_count=4, hc_lowrank=320
        )
        mc = SimpleNamespace(
            hf_text_config=text,
            dtype=t.bfloat16,
            enforce_eager=True,
            quantization=None,
            multimodal_config=SimpleNamespace(language_model_only=True),
        )
        pc = SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            enable_hc_sp=False,
            use_sequence_parallel_moe=False,
        )
        cfg = SimpleNamespace(
            model_config=mc, parallel_config=pc, lora_config=None, speculative_config=None
        )
        with (
            patch.object(t.cuda, "get_device_capability", return_value=(9, 0)),
            patch.object(t.cuda, "current_device", return_value=0),
            patch.object(t.cuda, "get_device_properties") as props,
            patch.object(model.envs, "VLLM_BATCH_INVARIANT", False),
        ):
            props.return_value.multi_processor_count = 132
            self.assertTrue(model.supported(cfg))
            for obj, key, value in (
                (mc, "enforce_eager", False),
                (mc, "quantization", "fp8"),
                (text, "model_type", "qwen3_5_text"),
                (text, "hc_count", 2),
                (pc, "enable_hc_sp", True),
                (pc, "pipeline_parallel_size", 2),
                (cfg, "lora_config", object()),
                (cfg, "speculative_config", object()),
                (props.return_value, "multi_processor_count", 128),
            ):
                with self.subTest(key=key), patch.object(obj, key, value):
                    self.assertFalse(model.supported(cfg))

    def test_selects_standalone_boundaries_and_refreshes_after_loading(self):
        t, model = self.t, self.model
        parent = model.Qwen4ExpForConditionalGeneration

        def init(instance, **kwargs):
            t.nn.Module.__init__(instance)
            layers = []
            for i in range(4):
                hc = SimpleNamespace(
                    config=SimpleNamespace(hc_per_branch_norm=True),
                    use_combine=True,
                    input_mix_weight_up=SimpleNamespace(
                        prefix=f"layers.{i}.attn_hyper_connection.input_mix_weight_up"
                    ),
                )
                layers.append(
                    SimpleNamespace(ple=object() if i == 2 else None, attn_hyper_connection=hc)
                )
            instance.language_model = SimpleNamespace(
                model=SimpleNamespace(start_layer=0, layers=layers)
            )

        with (
            patch.object(parent, "__init__", init),
            patch.object(model, "supported", return_value=True),
            patch.object(model, "TileGatedResidual", side_effect=lambda *a, **kw: Mock()) as cls,
        ):
            instance = model.TileOpsFlashNextForConditionalGeneration(vllm_config=object())
            self.assertEqual(instance.tile_mix_indices, [0, 2])
            self.assertEqual(
                [call.kwargs["prefix"] for call in cls.call_args_list],
                ["layers.0.attn_hyper_connection", "layers.2.attn_hyper_connection"],
            )

        layers = instance.language_model.model.layers
        selected = [layers[i].attn_hyper_connection for i in (0, 2)]
        from vllm.model_inspection import format_model_inspection

        selected[0].tile_calls = 4
        selected[1].tile_calls = 3
        self.assertIn("tile_mix_calls=[0:4,2:3]", format_model_inspection(instance))
        with patch.object(parent, "load_weights", return_value={"native"}) as load:
            for _ in range(2):
                self.assertEqual(instance.load_weights([]), {"native"})
            for hc in selected:
                self.assertEqual(hc.prepare.call_count, 2)
                hc._tile_joint = object()
            load.side_effect = RuntimeError("incomplete")
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                instance.load_weights([])
            for hc in selected:
                self.assertEqual(hc.prepare.call_count, 2)
                self.assertIsNone(hc._tile_joint)
