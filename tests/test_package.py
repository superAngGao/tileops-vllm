"""Check the public plugin surface, including an installed wheel outside the source tree."""

import importlib.util
import runpy
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class PackageTest(unittest.TestCase):
    def test_cli_only_changes_the_model_mapping(self):
        script = Path(__file__).resolve().parents[1] / "examples" / "qwen27" / "generate.py"
        vllm = SimpleNamespace(LLM=Mock(), SamplingParams=Mock())
        vllm.LLM.return_value.chat.return_value = [
            SimpleNamespace(outputs=[SimpleNamespace(text="ok")])
        ]
        with (
            patch.dict(sys.modules, {"vllm": vllm}),
            patch("tileops_vllm.models.version", return_value="0.35.0"),
            patch("builtins.print"),
        ):
            for extra in ([], ["--model-plugin"]):
                with patch.object(sys, "argv", [str(script), "/model", *extra]):
                    runpy.run_path(str(script), run_name="__main__")
        oot, model = (call.kwargs.copy() for call in vllm.LLM.call_args_list)
        self.assertEqual(
            list(model.pop("model_class_overrides")), ["Qwen3_5ForConditionalGeneration"]
        )
        self.assertEqual(oot, model)
        self.assertEqual(oot["attention_config"]["backend"], "CUSTOM")
        self.assertEqual(oot["additional_config"]["tileops_profile"], "qwen27-text")
        self.assertGreaterEqual(oot["max_num_batched_tokens"], 2048)

    def test_light_import(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, tileops_vllm; "
                "assert not any(k.startswith('tileops_vllm.adapters.') for k in sys.modules)",
            ],
            check=True,
        )

    @unittest.skipUnless(importlib.util.find_spec("vllm"), "requires vLLM")
    def test_registration_is_idempotent(self):
        from vllm.model_executor.custom_op import op_registry_oot

        from tileops_vllm.adapters import register_oot

        register_oot()
        register_oot()
        expected = {
            "ChunkGatedDeltaRule": "TileChunk",
            "QwenGatedDeltaNetAttention": "TileRecurrent",
            "VocabParallelEmbedding": "TileVocabEmbedding",
            "MergedColumnParallelLinear": "TileMerged",
            "QKVParallelLinear": "TileQKV",
            "RowParallelLinear": "TileRow",
            "ParallelLMHead": "TileLMHead",
        }
        found = {
            k: v.__name__
            for k, v in op_registry_oot.items()
            if v.__module__.startswith("tileops_vllm.adapters.")
        }
        self.assertEqual(found, expected)
