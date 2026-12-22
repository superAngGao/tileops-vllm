"""Check the public plugin surface, including an installed wheel outside the source tree."""

import importlib.util
import subprocess
import sys
import unittest


class PackageTest(unittest.TestCase):
    def test_no_model_dependency(self):
        self.assertIsNone(importlib.util.find_spec("tileops_vllm.models"))
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, tileops_vllm, tileops_vllm.runtime; "
                "assert 'tileops_vllm_nv' not in sys.modules",
            ],
            check=True,
        )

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
            "SiluAndMul": "TileSilu",
            "RMSNormGated": "TileGatedNorm",
            "GemmaRMSNorm": "TileGemma",
            "ChunkGatedDeltaRule": "TileChunk",
            "QwenGatedDeltaNetAttention": "TileRecurrent",
            "VocabParallelEmbedding": "TileVocabEmbedding",
            "MergedColumnParallelLinear": "TileMerged",
            "QKVParallelLinear": "TileQKV",
            "RowParallelLinear": "TileRow",
            "ParallelLMHead": "TileLMHead",
            "ApplyRotaryEmb": "TileVisionRotary",
            "Conv3dLayer": "TilePatch",
            "MMEncoderAttention": "TileVisionAttention",
        }
        found = {
            k: v.__name__
            for k, v in op_registry_oot.items()
            if v.__module__.startswith("tileops_vllm.adapters.")
        }
        self.assertEqual(found, expected)
