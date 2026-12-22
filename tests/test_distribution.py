"""Verify that the NVIDIA package extends, rather than replaces, the general plugin."""

import importlib.util
import subprocess
import sys
import unittest
from importlib.metadata import distribution


class DistributionTest(unittest.TestCase):
    def test_lazy_import(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, tileops_vllm_nv.models; "
                    "assert not {'torch', 'vllm', 'tileops_vllm'} & sys.modules.keys()"
                ),
            ],
            check=True,
        )

    @unittest.skipUnless(importlib.util.find_spec("tileops_vllm"), "install both wheels")
    def test_two_wheels_one_plugin(self):
        general = distribution("tileops-vllm")
        nv = distribution("tileops-vllm-nvidia")
        self.assertIn(f"tileops-vllm=={general.version}", nv.requires)
        plugins = [
            (ep.name, ep.value)
            for dist in (general, nv)
            for ep in dist.entry_points
            if ep.group == "vllm.general_plugins"
        ]
        self.assertEqual(plugins, [("tileops", "tileops_vllm:register")])
        self.assertIsNone(importlib.util.find_spec("tileops_vllm.models"))
        self.assertIsNotNone(importlib.util.find_spec("tileops_vllm_nv.models"))
