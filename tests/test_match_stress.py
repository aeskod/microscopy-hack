"""Paired stress conditions keep the labels, axes, and base measurement fixed."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts.match_stress import evaluate, rank, variants


class StressTests(unittest.TestCase):
    def test_paired_distortions_preserve_inputs_and_units(self):
        gate = np.arange(-36, 37, dtype=float)
        bias = np.arange(-60, 60, .8)
        original = bias[:, None] + 2 * gate
        sample = {"gate": gate, "bias": bias, "didv": original.copy()}
        groups = dict(variants(sample, np.pi / 2))
        self.assertEqual(len(groups), 7)
        self.assertIs(groups["control"], sample)
        np.testing.assert_array_equal(sample["didv"], original)
        for altered in groups.values():
            np.testing.assert_array_equal(altered["gate"], gate)
            np.testing.assert_array_equal(altered["bias"], bias)
            self.assertEqual(altered["didv"].shape, original.shape)
        # At the scan centre both waves reach one. Gate units differ from bias units.
        self.assertAlmostEqual(groups["gate_V_2.5"]["didv"][75, 36], original[75, 36] + 5.)
        self.assertAlmostEqual(groups["bias_mV_4.0"]["didv"][75, 36], original[75, 36] + 4.)
        np.testing.assert_allclose(groups["gate_V_2.5"]["didv"][:, [0, -1]], original[:, [0, -1]])
        np.testing.assert_allclose(groups["clip_0.85"]["didv"], np.minimum(original, np.quantile(original, .85)))

    def test_score_counts_near_and_outside_by_group(self):
        grid = [dict(theta=theta, eps=6., w0w1=.8) for theta in (1., 1.02, 1.04)]
        cases = [(i, label, {}) for i in range(3) for label in ("control", "shift")]
        metrics = evaluate(cases, grid, [0, 2, 1, 1, 2, 1])
        self.assertEqual(metrics["control"]["exact"], 3)
        self.assertEqual(metrics["shift"], dict(n=3, exact=1, near=2, outside=1, missing=0))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            evaluate(cases[:-1], grid, [0] * 5)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate(cases + cases[:1], grid, [0] * 7)

    @patch("scripts.match_stress.matcher")
    def test_rank_forwards_six_votes_and_keeps_refined_winner(self, factory):
        engine = factory.return_value
        engine.names = ("a", "b", "c")
        pair = [SimpleNamespace(name="b", score=.89), SimpleNamespace(name="a", score=.9)]
        engine.rank.return_value = pair
        engine._physical = Mock()
        engine._physical.refine_tie.return_value = pair
        self.assertEqual(rank(({}, [0, 1] * 3)), (1, 0, 0))
        engine._physical.refine_tie.assert_called_once_with({}, pair, ["a", "b"] * 3)
