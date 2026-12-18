import unittest

import numpy as np

from scripts.science_ipt_two_attribution import Fields, OBS_GRID, features, grid, move, transport


class TestTwoAttribution(unittest.TestCase):
    def test_transport_recovers_translation_and_ignores_total_mass(self):
        a = np.maximum(1-abs(OBS_GRID+6)/2, 0.)
        b = 2*np.maximum(1-abs(OBS_GRID-2.5)/2, 0.)
        self.assertAlmostEqual(transport(a, b), 8.5)
        self.assertAlmostEqual(transport(a, 3*a), 0.)
        self.assertAlmostEqual(features(b)["centroid"]-features(a)["centroid"], 8.5)

    def test_nested_interpolant_preserves_samples_and_causality(self):
        cpu, fine = grid(.25), grid(.03125)
        sigma = 1/(cpu-3.14+.03j)
        before = Fields(cpu, sigma, 2., 1.7, .3)
        after = move(before, fine)
        np.testing.assert_allclose(after.sigma[::8], before.sigma, rtol=2.e-15, atol=0.)
        self.assertTrue((after.sigma.imag < 0).all())
        self.assertEqual((after.mu, after.vf, after.vc), (before.mu, before.vf, before.vc))


if __name__ == "__main__":
    unittest.main()
