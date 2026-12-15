import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cascade_science.pseudo import make_pseudo_trials, summarize_trials


class PseudoTests(unittest.TestCase):
    def setUp(self):
        self.points = [
            SimpleNamespace(name="a", theta=1.00, eps=4.0, w0w1=0.8),
            SimpleNamespace(name="b", theta=1.02, eps=5.0, w0w1=0.8),
            SimpleNamespace(name="c", theta=1.08, eps=4.0, w0w1=0.7),
        ]

    def test_trials_repeat_by_seed_and_cover_all_levels(self):
        nu = np.linspace(-3.0, 3.0, 7)
        bias = np.linspace(-10.0, 10.0, 11)
        reference = np.arange(3 * len(nu) * len(bias), dtype=float).reshape(3, len(nu), len(bias))
        theory = SimpleNamespace(points=self.points)

        def fake_render(theory, nu, bias, nuisance, model=None):
            return reference[model:model + 1] + nuisance.bias_offset_mv

        with patch("cascade_science.pseudo.render", side_effect=fake_render):
            arrays, rows = make_pseudo_trials(theory, nu, bias, reference, seed=19)
            repeated, repeated_rows = make_pseudo_trials(theory, nu, bias, reference, seed=19)
            changed, _ = make_pseudo_trials(theory, nu, bias, reference, seed=20)

        self.assertEqual(arrays.shape, (15, len(nu), len(bias)))
        np.testing.assert_array_equal(arrays[:3], reference)
        np.testing.assert_array_equal(arrays, repeated)
        np.testing.assert_array_equal(changed[:3], reference)
        self.assertFalse(np.array_equal(arrays[3:], changed[3:]))
        self.assertEqual(rows, repeated_rows)
        self.assertEqual({tuple(row) for row in rows}, {tuple(rows[0])})
        for truth_index in range(3):
            self.assertEqual(
                [(row["level"], row["replicate"]) for row in rows if row["truth_index"] == truth_index],
                [("clean", 0), ("mild", 0), ("mild", 1), ("strong", 0), ("strong", 1)],
            )
        json.dumps(rows, allow_nan=False)

    def test_subset_filters_truth_and_candidates_and_preserves_ties(self):
        rows = [
            {"level": "mild", "replicate": 0, "truth_index": index, "truth_name": point.name}
            for index, point in enumerate(self.points)
        ]
        scores = [
            [0.0, 0.0, 0.1],
            [0.1, 0.4, 0.2],
            [0.2, 0.4, 0.2],
        ]
        full, predictions = summarize_trials(scores, rows, self.points)
        self.assertAlmostEqual(full["mild"]["exact"], 1 / 3)
        self.assertAlmostEqual(full["mild"]["near"], 2 / 3)
        self.assertEqual(predictions[1]["truth_rank"], 2)
        self.assertEqual(predictions[2]["truth_rank"], 3)
        self.assertEqual(predictions[1]["prediction_name"], "a")

        subset, predictions = summarize_trials(scores, rows, self.points, candidate_indices=[2, 1])
        self.assertEqual(subset["mild"]["n_trials"], 2)
        self.assertEqual(subset["mild"]["exact"], 0.5)
        self.assertEqual(subset["mild"]["numerically_tied_best_n"], 2)
        self.assertEqual([row["prediction_name"] for row in predictions], ["b", "b"])
        self.assertEqual([row["truth_rank"] for row in predictions], [1, 2])
        json.dumps(subset, allow_nan=False)
