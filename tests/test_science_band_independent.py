import unittest

import numpy as np
from scipy.integrate import quad

from cascade_science.band_independent import blocked, make_band, match
from cascade_science.thermal_filter import instrument


class BandIndependentTest(unittest.TestCase):
    def setUp(self):
        self.beta = 1/(6*.08617333262)
        self.omega = np.pi*(2*np.arange(12)+1)/self.beta

    def test_spectral_positivity_normalization_and_sign(self):
        x = np.r_[-75., np.arange(-22., 23.), 75.]
        pole = 1/(1j*self.omega-x[:, None])
        right = make_band(self.omega[3:7], 1)
        left = make_band(self.omega[3:7], -1)
        central = make_band(self.omega[:2])
        smooth_indices = [2, 3, 4, 6, 10]
        smooth = make_band(self.omega[smooth_indices], 1, floor=1.)
        for item, indices in ((right, slice(3, 7)), (left, slice(3, 7)), (central, slice(2)),
                              (smooth, smooth_indices)):
            self.assertGreaterEqual(item.kernel(x).min(), 0.)
            self.assertAlmostEqual(quad(item.kernel, -np.inf, np.inf)[0], 1.)
            np.testing.assert_allclose(item.imaginary_axis(pole[:, indices]), item.kernel(x), atol=1.e-12)
        delta = right.kernel(x)-left.kernel(x)
        np.testing.assert_allclose(delta, -delta[::-1], atol=1.e-14)
        self.assertGreater(delta[x == 14.].item(), 0.)

    def test_certified_filter_on_disjoint_spectral_atoms(self):
        bias = np.arange(-59.8, 60., .8)
        x = np.array([-160., -37.4, -14.9, -1.11, 1.07, 13.9, 26.7, 63.1, 180.])
        band = make_band(self.omega[3:7], 1)
        m = match(band, bias, self.beta, 1.)
        self.assertAlmostEqual(m.weights.sum(), 1.)
        self.assertGreaterEqual(m.weights.min(), 0.)
        self.assertLessEqual(abs(m.observed(instrument(x[:, None]-bias, self.beta, 1.))-band.kernel(x)).max(),
                             m.certificate()["bound"])

    def test_holdout_gap_positive_gain_and_missing_gate(self):
        gate = np.arange(2, 32)
        y = .4*gate+5
        valid = np.ones(len(gate), bool)
        valid[12] = False
        values, fitted = blocked(gate, y, {"right": gate, "wrong": -gate}, valid)
        self.assertLess(values["right"]["rmse"], 1.e-12)
        self.assertLess(values["trend"]["delta_rmse"], 1.e-12)
        self.assertEqual(values["wrong"]["rmse"], values["mean"]["rmse"])
        self.assertTrue(np.isnan(fitted["right"][~valid]).all())
        self.assertEqual([b["train"] for b in values["right"]["blocks"]], [22, 22, 22, 21, 22])


if __name__ == "__main__":
    unittest.main()
