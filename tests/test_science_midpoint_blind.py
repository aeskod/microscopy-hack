"""Independent checks of the filters used in the midpoint resolution experiment."""

import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import expit, j1

from scripts.science_ipt_midpoint_blind import KB, kernel, midpoint, positive_average


class MidpointBlindTests(unittest.TestCase):
    def test_first_harmonic_of_current(self):
        v = np.array([-2.0, -0.21, -0.071, 0.0, 0.034, 0.38])
        for temperature, rms in [(6.0, 1.0), (0.2, 0.2)]:
            peak = np.sqrt(2) * rms
            t = KB * temperature

            def harmonic(energy):
                def integrand(theta):
                    c = np.cos(theta)
                    return c * expit((energy + peak * c) / t)

                return 2 * quad(integrand, 0, np.pi, epsabs=1e-13)[0] / (np.pi * peak)

            expected = np.array([harmonic(energy) for energy in v])
            actual, bound = kernel(v, temperature, rms)
            self.assertLessEqual(np.max(np.abs(expected - actual)), bound + 1e-11)

    def test_midpoint_and_instrument_transforms(self):
        t = 6 * KB
        u = 1.0
        q = 1.21
        midpoint_ft = 2 * quad(lambda x: midpoint(x, 6) * np.cos(q * x), 0, 40)[0]
        measured_ft = 2 * quad(
            lambda x: kernel(np.array([x]), 6, u)[0][0] * np.cos(q * x), 0, 40
        )[0]
        self.assertAlmostEqual(midpoint_ft, 1 / np.cosh(np.pi * t * q), places=11)
        z = q * np.sqrt(2) * u
        self.assertAlmostEqual(measured_ft, np.pi * t * q / np.sinh(np.pi * t * q) * 2 * j1(z) / z,
                               places=11)

    def test_positive_lower_bound(self):
        matrix = np.array([[0.1, 0.8], [0.3, 0.4]])
        target = np.array([0.5, 0.6])
        weights, lower = positive_average(matrix, target)
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertAlmostEqual(lower, 0.2125)
        self.assertAlmostEqual(np.max(np.abs(matrix @ weights - target)), lower)


if __name__ == "__main__":
    unittest.main()
