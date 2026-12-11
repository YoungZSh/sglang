"""CPU protocol/layout contracts; GPU execution has a separate test file."""

import unittest

import torch
from sglang.kernels.ops.pplx_isolated_conv import reference
from sglang.srt.entrypoints.systemone.isolated import pack_questions, probabilities
from sglang.srt.layers.attention.pplx_isolated import (
    build_layout,
    native_gated_rms_norm,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class PplxIsolatedTests(unittest.TestCase):
    def test_gdn_norm_preserves_transformers_rounding(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNormGated

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                generator = torch.Generator().manual_seed(123)
                x = torch.randn(64, 128, generator=generator).to(dtype)
                z = torch.randn(64, 128, generator=generator).to(dtype)
                norm = Qwen3_5RMSNormGated(128).to(dtype)
                with torch.no_grad():
                    norm.weight.copy_(
                        (1 + 0.15 * torch.randn(128, generator=generator)).to(dtype)
                    )
                    expected = norm(x, z)
                    actual = native_gated_rms_norm(
                        x, z, norm.weight, norm.variance_epsilon
                    )
                self.assertTrue(torch.equal(actual, expected))

    def test_report_shared_and_markers_preserved(self):
        packed, anchors, labels = pack_questions(
            [([1, 9, 2, 8], [11, 12], []), ([1, 9, 3, 4, 8], [12, 11], [])], 9, 8, 7
        )
        self.assertEqual(packed, [1, 9, 2, 8, 3, 4, 8])
        self.assertEqual(anchors, [3, 6])
        self.assertEqual(labels, [[11, 12], [12, 11]])

    def test_bad_prefix_or_too_long_refused(self):
        with self.assertRaisesRegex(ValueError, "exact encoded report"):
            pack_questions([([1, 9, 8], [11], []), ([2, 9, 8], [11], [])], 9, 8, 9)
        with self.assertRaisesRegex(ValueError, "no truncation"):
            pack_questions([([1, 9, 8], [11], [])], 9, 8, 2)

    def test_logits_order_temperature_and_incomplete_rows(self):
        # Common full-vocabulary log-softmax offsets cancel, even far below -1000.
        rows = probabilities(
            [[(-1000.0, 11, None), (-1002.0, 12, None)]], [[12, 11]], 2.0
        )
        self.assertAlmostEqual(rows[0][0], 0.26894142137)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            probabilities([], [[11]], 1.0)
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            probabilities([[(-1.0, 11, None)]], [[11, 12]], 1.0)

    def test_layout_attention_positions_and_conv_boundaries(self):
        # Two reports, each with two questions. The special-token values are arbitrary.
        ids = [1, 9, 3, 8, 5, 8, 9, 8, 8]
        layout = build_layout(ids, [6, 3], 9, 8, 4, "cpu")
        self.assertEqual(layout.positions.tolist(), [0, 1, 2, 3, 2, 3, 0, 1, 1])
        self.assertEqual(layout.block_unit.tolist(), [0, 0, 1, 1])
        self.assertEqual(layout.prev[0].tolist(), [-1, 0, 1, 2, 1, 4, -1, 6, 6])
        self.assertEqual(layout.state_idx.tolist(), [0, 1, 6])
        self.assertEqual(layout.cu_state.tolist(), [0, 2, 3])
        self.assertEqual(layout.cu_block.tolist(), [0, 2, 4, 5, 6])
        groups = [
            layout.kidx[a:b].tolist()
            for a, b in zip(layout.cu_k.tolist(), layout.cu_k.tolist()[1:])
        ]
        self.assertEqual(
            groups,
            [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3], [0, 1, 4, 5], [6, 7, 8], [6, 7], [6, 8]],
        )
        x = torch.arange(1.0, 10.0).reshape(1, 1, 9)
        result = reference(x, torch.ones(1, 4), layout.prev)
        self.assertEqual(result[0, 0, 4].item(), 8.0)
        self.assertEqual(result[0, 0, 8].item(), 16.0)

    def test_malformed_prefill_rejected(self):
        for ids, lengths in [
            ([1, 2], [2]),
            ([8, 9, 8], [3]),
            ([1, 9, 8], [2]),
            ([9, 9, 8], [3]),
            ([1, 9, 8], [0, 3]),
        ]:
            with self.subTest(ids=ids, lengths=lengths), self.assertRaises(ValueError):
                build_layout(ids, lengths, 9, 8, 4, "cpu")


if __name__ == "__main__":
    unittest.main()
