"""Exercise the pre-mutation decision and per-forward slot mapping without a model."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("torch") and find_spec("vllm"), "requires torch and vLLM")
class DecodeTest(unittest.TestCase):
    def setUp(self):
        import torch
        from tileops_vllm.adapters import gdn as ad

        self.t = torch
        self.ad = ad
        self.ids = torch.tensor([3, 0, -1, 1], dtype=torch.int32)

    def test_context_lifetime(self):
        ad = self.ad
        ctx = SimpleNamespace(additional_kwargs={})
        with (
            patch.object(ad, "is_forward_context_available", return_value=True),
            patch.object(ad, "get_forward_context", return_value=ctx),
        ):
            first = ad._decode_slots(self.ids, 4)
            self.assertIs(first, ad._decode_slots(self.ids, 4))
            self.assertEqual(first[0].tolist(), [3, 0, 0, 1])
            self.assertEqual(first[1].tolist(), [2, -1, -1, 0])
            self.assertEqual(ad._decode_slots(self.ids, 2)[1].tolist(), [2, -1])
            self.assertIsNot(first, ad._decode_slots(self.ids.clone(), 4))
            self.assertEqual(self.ids.tolist(), [3, 0, -1, 1])
            ctx.additional_kwargs = {}
            self.ids.fill_(2)
            self.assertEqual(ad._decode_slots(self.ids, 4)[1].tolist(), [1] * 4)

    def test_decode(self):
        t, ad = self.t, self.ad
        layer = object.__new__(ad.TileRecurrent)
        t.nn.Module.__init__(layer)
        layer._tile_decode = True
        layer.dt_bias = t.ones(48, dtype=t.bfloat16)
        layer.A_log = t.zeros(48)
        layer.activation = "silu"
        layer.conv1d = SimpleNamespace(weight=t.zeros(10240, 1, 4, dtype=t.bfloat16), bias=None)
        history = t.zeros(5, 10240, 3, dtype=t.bfloat16)
        pool = t.zeros(5, 49, 128, 128)
        layer.kv_cache = (history, pool[:, :48])
        meta = SimpleNamespace(
            num_actual_tokens=4,
            non_spec_state_indices_tensor=self.ids,
            spec_sequence_masks=None,
            num_prefills=0,
        )
        inp = t.zeros(4, 16384, dtype=t.bfloat16)[:, :10240]
        b, a = t.zeros(4, 96, dtype=t.bfloat16).chunk(2, dim=-1)
        out = t.full((5, 48, 128), -1, dtype=t.bfloat16)

        def call():
            return layer._forward_core_decode_non_spec(inp, b, a, out, meta)

        op = Mock(
            supports_padded_decode_pool=False,
            supports_pooled_decode_out=True,
            dt_bias_dtype=t.bfloat16,
        )

        def update(q, k, v, g, beta, state, *, state_indices, A_log, dt_bias, **kw):
            self.assertEqual(state.data_ptr(), pool[1].data_ptr())
            self.assertEqual(state_indices.tolist(), [2, -1, -1, 0])
            self.assertEqual(dt_bias.data_ptr(), layer.dt_bias.data_ptr())
            dst = kw.get("out", t.empty_like(v))
            dst.fill_(1)
            if kw:
                self.assertEqual(out.data_ptr(), dst.data_ptr())
                dst[state_indices < 0] = 0
            return dst, state

        op.side_effect = update
        with (
            t.inference_mode(),
            patch.object(ad.runtime.QwenRoutes, "_tile_profile", {"decode"}),
            patch.object(ad, "recurrent", return_value=op),
            patch.object(ad.qwen, "is_conv_state_dim_first", return_value=True),
            patch.object(ad.qwen, "causal_conv1d_update", return_value=inp) as conv,
            patch.object(
                ad.qwen.QwenGatedDeltaNetAttention,
                "_forward_core_decode_non_spec",
                return_value="native",
            ) as fallback,
        ):
            self.assertEqual(call(), "native")
            op.supports_padded_decode_pool = True
            for key, value in (
                ("spec_sequence_masks", True),
                ("num_prefills", 1),
                ("non_spec_state_indices_tensor", self.ids.long()),
                ("num_actual_tokens", 5),
            ):
                with patch.object(meta, key, value):
                    self.assertEqual(call(), "native")
            with patch.object(layer, "kv_cache", (history, pool[:, :48].transpose(-1, -2))):
                self.assertEqual(call(), "native")
            conv.assert_not_called()
            op.assert_not_called()
            fallback.reset_mock()
            for direct in (True, False):
                out.fill_(-1)
                op.supports_pooled_decode_out = direct
                call()
                conv.assert_called_once()
                self.assertEqual(conv.call_args.kwargs["conv_state_indices"].tolist(), [3, 0, 0, 1])
                self.assertEqual(out[:, 0, 0].tolist(), [1, 0, 0, 1, -1])
                conv.reset_mock()
            with (
                patch.object(ad.runtime.QwenRoutes, "_tile_profile", {"decode", "conv"}),
                patch.object(ad, "_conv_update") as build,
            ):
                # A different history layout still uses vLLM's update once.
                call()
                conv.assert_called_once()
                conv.reset_mock()
                build.assert_not_called()
                packed_history = t.zeros(5, 3, 10240, dtype=t.bfloat16).transpose(1, 2)
                with patch.object(layer, "kv_cache", (packed_history, pool[:, :48])):
                    build.return_value = Mock(return_value=inp)
                    call()
                    conv.assert_not_called()
                    build.return_value.assert_called_once()
                    args, kw = build.return_value.call_args
                    self.assertEqual(args[2].data_ptr(), packed_history[1].data_ptr())
                    self.assertEqual(kw["conv_state_indices"].tolist(), [2, -1, -1, 0])
            op.side_effect = RuntimeError("kernel error")
            with self.assertRaisesRegex(RuntimeError, "kernel error"):
                call()
            conv.assert_called_once()
            fallback.assert_not_called()

    def test_prefill_is_gated(self):
        ad = self.ad
        layer = object.__new__(ad.TileChunk)
        self.t.nn.Module.__init__(layer)
        layer._supported = True
        with (
            patch.object(ad.runtime.QwenRoutes, "_tile_profile", {"gdn"}),
            patch.object(ad.ChunkGatedDeltaRule, "forward_native", return_value="native"),
        ):
            self.assertEqual(layer.forward_native(output_final_state=True), "native")

    def test_prefill(self):
        t, ad = self.t, self.ad
        layer = object.__new__(ad.TileChunk)
        t.nn.Module.__init__(layer)
        layer._supported = True
        q = t.zeros(1, 7, 16, 128, dtype=t.bfloat16)
        v = t.zeros(1, 7, 48, 128, dtype=q.dtype)
        gates = t.zeros(1, 7, 48)
        state = t.zeros(2, 48, 128, 128)
        offsets = t.tensor([0, 3, 7], dtype=t.int32)
        kw = dict(
            q=q,
            k=q,
            v=v,
            g=gates,
            beta=gates,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=False,
            cu_seqlens=offsets,
        )
        with (
            t.inference_mode(),
            patch.object(ad.runtime.QwenRoutes, "_tile_profile", {"gdn"}),
            patch.object(ad.ChunkGatedDeltaRule, "forward_native", return_value="native"),
            patch.object(ad, "gdn", return_value=None) as build,
        ):
            for key, value in (
                ("initial_state", state.transpose(2, 3)),
                ("core_attn_out", v),
                ("g", gates.bfloat16()),
                ("beta", gates.bfloat16()),
                ("output_final_state", False),
                ("use_qk_l2norm_in_kernel", True),
                ("cu_seqlens", None),
                ("cu_seqlens", offsets.float()),
                ("cu_seqlens", t.tensor([0, 0, 3, 0, 7, 0])[::2]),
                ("aiter_prefill_metadata", object()),
                ("k", q[:, :, :1]),
            ):
                with self.subTest(key=key):
                    self.assertEqual(layer.forward_native(**{**kw, key: value}), "native")
            build.assert_not_called()
            self.assertEqual(layer.forward_native(**kw), "native")
            build.assert_called_once_with(t.int32)
            y, last = v.clone(), state.clone()
            build.return_value = op = Mock(return_value=(y, last))
            for cu in (offsets, offsets.long()):
                result = layer.forward_native(**{**kw, "cu_seqlens": cu})
                self.assertIs(result[0], y)
                self.assertIs(result[1], last)
                self.assertIs(op.call_args.kwargs["cu_seqlens"], cu)
                self.assertIs(op.call_args.args[-1], state)
                build.assert_called_with(cu.dtype)
            op.side_effect = RuntimeError("launch error")
            with self.assertRaisesRegex(RuntimeError, "launch error"):
                layer.forward_native(**kw)
