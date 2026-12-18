"""Conservation and reflection checks independent of the downloaded tables."""
import unittest

import numpy as np

from cascade_science.qmc_spectra import (Local, combine, contrast_stats, double_center,
                                         energy_matrix, linear_grid)
from cascade_science.tunnel_transfer import Band


class QmcTables(unittest.TestCase):
    def test_duplicate_and_sort(self):
        x, y, spread = combine([3, 1, 1, 2], [[5., 4.], [2., 1.], [0., 2.], [3., 4.]])
        np.testing.assert_array_equal(x, [1., 2., 3.])
        np.testing.assert_allclose(y[0], [1., 1.5])
        self.assertEqual(spread, 2.)

    def test_affine_positive_and_no_extrapolation(self):
        w = np.array([-100., -1.01, -.55, .1, .2, 2., 100.])
        e = np.array([-1., 0., .8])
        z, k = [-.2, .1], [1./3, 2./3]
        op = energy_matrix(w, e, z, k)
        np.testing.assert_allclose(op@(1.+w), 1.+e, atol=1.e-14)
        self.assertGreaterEqual(op.min(), 0.)
        with self.assertRaises(ValueError):
            energy_matrix(w, [100.], z, k)
        with self.assertRaises(ValueError):
            energy_matrix(w, e, z, [.5, .5])

    def test_brackets_and_reflection(self):
        m, g = linear_grid([-1., .5, 2.5], [-1., -.5, .5, 1.5])
        np.testing.assert_allclose(g, [0., 1.5, 0., 2.])
        np.testing.assert_allclose(m@[-1., .5, 2.5], [-1., -.5, .5, 1.5])
        a = np.arange(12.).reshape(4, 3)+.5
        local = Local(5, np.arange(-2., 2.), np.arange(-1., 2.), a, {})
        for side in (-1, 1):
            y, _ = local.sample(a, [1., 2.], side=side)
            np.testing.assert_allclose(y, a[[1, 0], ::-1])
        with self.assertRaises(ValueError):
            local.sample(a, [2.1])

    def test_integral_half_filling(self):
        w = np.arange(-10., 11.)
        a = np.ones((2, len(w)))*1.2
        m, n, q = Local(2, np.array([0., .2]), w, a, {}).integrals()
        np.testing.assert_allclose(m, 24.)
        np.testing.assert_allclose(n, 12.)
        np.testing.assert_allclose(q, 0., atol=1.e-13)

    def test_separable_null_and_alternative(self):
        w = np.linspace(-1., 1., 9)
        x = np.arange(5.)[:, None]
        b = Band.interval(w, .25, 1.)
        u = np.exp(.2*x*w**2)
        v = np.exp(.3*x-.5*w)*u
        np.testing.assert_allclose(double_center(b.transform(v)-b.transform(u)), 0., atol=5.e-16)
        r = b.transform(v*np.exp(.2*x*w))-b.transform(u)
        s = contrast_stats(r, -.5*r)
        self.assertAlmostEqual(s["correlation"], -1.)
        self.assertAlmostEqual(s["slope"], -2.)
        self.assertGreater(s["diff_error"], s["diff_observed"])
        self.assertIsNone(contrast_stats(r, np.zeros_like(r))["slope"])
