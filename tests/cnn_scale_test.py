"""Проверки контракта, парности и оценки на Sage."""
import unittest

import numpy as np
import torch

from cnn_scale_data import hashes, key_indices, validate_hashes
from cnn_scale_metrics import decode, evaluate, summarize
from cnn_scale_train import CUTS, model, orders


class ScaleTests(unittest.TestCase):
    def test_keys(self):
        valid = np.array([[85, 499, 2, 3], [0, 4, 0, 0]])
        key_indices(valid, 0, 500)
        key_indices(np.array([[5, 500, 1, 0]]), 500, 501)
        for bad in ([0, 500, 0, 0], [86, 0, 0, 0], [0, 0, 3, 0], [0, 0, 0, 4],
                    [-1, 0, 0, 0], valid[0]):
            with self.assertRaises(ValueError):
                key_indices(np.array([valid[0], bad]), 0, 500)

    def test_leaks_and_nesting(self):
        x = np.arange(6).reshape(3, 2)
        keys = np.arange(3)
        old = validate_hashes(keys[:2], x[:2], {}, set())
        validate_hashes(keys[::-1], x[::-1], old, set())
        with self.assertRaises(ValueError):
            validate_hashes(keys, x, {}, set(hashes(x[1:])))
        with self.assertRaises(ValueError):
            validate_hashes(keys, x[::-1], old, set())
        with self.assertRaises(ValueError):
            validate_hashes(keys, x[[0, 1, 1]], {}, set())

    def test_pair(self):
        a, b = model("bce", 17), model("ce", 17)
        self.assertEqual((a[-1].out_features, b[-1].out_features), (3, 86))
        for x, y in zip(a[:-1].parameters(), b[:-1].parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))
        p = orders(5160, 43)
        np.testing.assert_array_equal(p, orders(5160, 43))
        np.testing.assert_array_equal(np.sort(p), np.tile(np.arange(5160), (40, 1)))
        self.assertEqual(CUTS[2::3], (1640, 16160, 161280))

    def test_grid_steps(self):
        grid = np.array([[1., 7, .8], [1.06, 8, .8]])
        p = decode(np.zeros((1, 3)), grid, "bce")
        np.testing.assert_allclose(p["continuous"], [[1.05, 7, .8]])
        np.testing.assert_array_equal(p["nearest"], grid[1:])
        np.testing.assert_array_equal(decode(np.array([[1., -2.]]), grid, "ce")["argmax"], grid[:1])

    def test_official(self):
        y = np.tile([1., 6, .8], (3, 1))
        p = y + [[0, 0, 0], [.02, 1., 0], [0, 0, .1]]
        result = evaluate(y, p, ["easy", "medium", "hard"], True)
        self.assertEqual((result["exact"], result["near"], result["weighted"]), (1, 2, 50.))
        self.assertAlmostEqual(result["bias_theta"], .02/3)
        self.assertAlmostEqual(result["rmse_eps"], 1/np.sqrt(3))
        self.assertAlmostEqual(result["mae_w0w1"], .1/3)
        self.assertNotIn("weighted", evaluate(y, p, [], False))

    def test_seed_sd(self):
        rows = [dict(seed=s, score=i) for i, s in enumerate([17, 43, 91])]
        self.assertEqual(list(summarize(rows, [])), [dict(score=1, score_sd=1)])
        with self.assertRaises(ValueError):
            list(summarize(rows[:-1], []))
