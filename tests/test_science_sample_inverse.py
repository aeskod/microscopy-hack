import unittest

import numpy as np

from cascade_science.sample_inverse import common, estimate, METHODS, pool


class SampleTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(24)/10
        self.z = np.random.default_rng(4365).normal(size=(4, 24, 11))
        self.y = self.z[2].copy()

    def test_invariance(self):
        tr = np.r_[0:5, 17:24]
        y = self.y.copy()
        y[5:17] = np.nan
        for key in METHODS:
            fit = estimate(self.x, y, self.z, tr, key)
            self.assertEqual(np.argmin(fit.error), 2)
            np.testing.assert_allclose(fit.predicted[2], self.y, atol=2.e-14)
            np.testing.assert_allclose(fit.error, estimate(self.x, self.y, self.z, tr, key).error)

    def test_offset_and_gain(self):
        x, y = self.x, self.y
        use = np.arange(len(x))
        shifted = 1.6*y+(x*x)[:, None]
        best = estimate(x, shifted, self.z, use, "gain2")
        self.assertAlmostEqual(best.gain[2], 1.6)
        self.assertAlmostEqual(best.error[2], 0.)
        self.assertEqual(estimate(x, -y, self.z, use, "gain2").gain[2], 0.)

    def test_gap(self):
        tr = np.r_[0:3, 6:11]
        y = self.y.copy()
        y[6:] += 100.
        result = estimate(self.x, y, self.z, tr, "difference")
        self.assertAlmostEqual(result.error[2], 0.)
        ok = np.ones(self.z.shape[:2], bool)
        ok[0, 2:7] = False
        ok[2, 4:8] = False
        good, bad = common(self.x, y, self.z, ok, ~ok, 2, 0, "difference")
        self.assertEqual((good["rows"], good["pairs"]), (18, 16))
        self.assertIsNone(bad["delta"])
        np.testing.assert_allclose(pool([[1., 0.], [2., 3.]]), [1.5, 1.5])


if __name__ == "__main__":
    unittest.main()
