"""Independent checks of the joint regional search and its calibration."""

import unittest

import numpy as np
from scipy.optimize import minimize

from cascade_science.history_matching import (BIAS, NU, Moments, bounds, merge, minimax,
                                              moments, regions, search, threshold)


class HistoryTests(unittest.TestCase):
    def test_partition_and_pooling(self):
        masks = regions()
        np.testing.assert_array_equal(np.sum(masks, axis=0), np.ones((67, 73)))
        self.assertEqual([int(row.sum()) for row in masks], [598, 483, 598, 546, 441, 546,
                                                            598, 483, 598])
        self.assertTrue(masks[4][NU == -1][:, BIAS == 10].item())
        rng = np.random.default_rng(2)
        x, y = rng.normal(size=(2, 4, len(NU), len(BIAS)))
        pooled = merge(moments(x, y, masks), [r.sum() for r in masks])
        direct = moments(x, y, [np.logical_or.reduce(masks[k:k+3]) for k in (0, 3, 6)])
        for name in vars(pooled):
            np.testing.assert_allclose(getattr(pooled, name), getattr(direct, name), atol=1e-12)

    def test_cannot_mix_settings_or_local_affine_parameters(self):
        # Setting 0 explains the first band and setting 1 the second. Neither
        # can explain both. A third setting requires incompatible backgrounds.
        x = np.array([[[1, -1], [-1, 1]], [[-1, 1], [1, -1]], [[1, -1], [5, 3]]], float)
        y = np.array([[[1, -1], [1, -1]]], float)
        masks = [np.indices((2, 2))[0] == r for r in range(2)]
        m = moments(x, y, masks)
        best = np.full((1, 1), np.inf)
        search(m, 1, best)
        self.assertAlmostEqual(best.item(), np.sqrt(0.8), places=6)
        errors, gain, offset = minimax(m.select(np.arange(3), np.zeros(3, int)))
        np.testing.assert_allclose(gain, [0, 0, .2], atol=1e-6)
        np.testing.assert_allclose(offset, [0, 0, -.4], atol=1e-6)
        np.testing.assert_allclose(errors.max(0), [1, 1, .8], atol=1e-6)

    def test_against_independent_epigraph_solver(self):
        rng = np.random.default_rng(99)
        n = 36
        x = rng.normal(size=(n, 9, 11)) + rng.normal(size=(n, 9, 1))
        y = rng.normal(size=x.shape) + 1.6 * x + rng.normal(size=(n, 9, 1))
        masks = [np.indices((9, 11))[0] == r for r in range(9)]
        m = moments(x, y, masks).select(np.arange(n), np.arange(n))
        errors, gains, offsets = minimax(m, 33)
        for i in range(n):
            def loss(z):
                return np.mean((y[i] - z[0]*x[i] - z[1])**2, axis=1)
            result = minimize(lambda z: z[2], [1., 0., 20.], method='SLSQP',
                              bounds=[(0, None), (None, None), (0, None)],
                              constraints={'type': 'ineq', 'fun': lambda z: z[2] - loss(z)},
                              options={'ftol': 1e-10})
            self.assertTrue(result.success)
            self.assertAlmostEqual(result.fun, errors[:, i].max(), places=6)
            np.testing.assert_allclose(loss((gains[i], offsets[i])), errors[:, i], atol=1e-10)

    def test_pruning_and_streaming_equal_exhaustive(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(15, 3, 40))
        y = np.concatenate([2*x[:3] - 3, -x[3:7]])
        masks = [np.indices((3, 40))[0] == r for r in range(3)]
        m = moments(x, y, masks)
        lo, hi = bounds(m)
        i, j = np.indices(lo.shape)
        all_mse = minimax(m.select(i.ravel(), j.ravel()), 36)[0].max(0).reshape(lo.shape)
        self.assertTrue((lo <= all_mse + 1e-8).all())
        self.assertTrue((all_mse <= hi + 1e-8).all())
        expected = np.sqrt(all_mse.reshape(5, 3, 7).min(0))
        scores = np.full((3, 7), np.inf)
        kept = sum(search(moments(block, y, masks), 3, scores, 21)
                   for block in [x[:6], x[6:]])
        self.assertLess(kept, lo.size)
        np.testing.assert_allclose(scores, expected, atol=1e-5)
        np.testing.assert_allclose(scores[:, :3].diagonal(), 0., atol=1e-5)

    def test_calibration_order_and_invalid_inputs(self):
        self.assertEqual(threshold(np.arange(99)[::-1]), 94.)
        self.assertEqual(threshold(np.ones(19)), 1.)
        for invalid in (np.ones(18), np.full(30, np.nan), np.full(40, -1)):
            with self.assertRaises(ValueError):
                threshold(invalid)

    def test_dominant_region_and_nonnegative_gain(self):
        m = Moments(np.zeros((3, 1)), np.array([[0.], [1.], [-1.]]), np.ones((3, 1)),
                    np.array([[10.], [2.], [2.]]), np.array([[-1.], [0.], [0.]]))
        errors, gain, offset = minimax(m, 36)
        self.assertLess(gain.item(), 1e-8)
        self.assertAlmostEqual(offset.item(), 0.)
        self.assertAlmostEqual(errors.max(), 10.)
