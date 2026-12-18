import unittest

import numpy as np

from science_ipt_ab_referee import contrast, interp, lobe, mismatch, resolution


class ABRefereeTests(unittest.TestCase):
    def test_common_shift_drops_out_of_width(self):
        x = np.linspace(.85, 3.35, 101)
        shift = 7 * np.sin(2 * np.pi * x)
        results = mismatch(x, 48 + shift, -58 + shift + 2*x, holdout=True)
        self.assertAlmostEqual(results["affine_rms"], 0)
        self.assertAlmostEqual(results["affine_minimax"], 0)
        self.assertAlmostEqual(results["contrast_difference"], 0)
        self.assertAlmostEqual(results["heldout_affine_rms"], 0)

    def test_central_change_survives_a_common_affine_correction(self):
        x = np.linspace(.85, 3.35, 101)
        bump = 6 * np.maximum(0, 1 - abs(x-3) / .3)
        results = mismatch(x, 45 + 3*x + bump, -70 + 3*x, holdout=True)
        self.assertAlmostEqual(results["ptp"], 6)
        self.assertAlmostEqual(results["contrast_difference"], 6)
        self.assertAlmostEqual(results["pair_fit_rms"], results["affine_rms"] / 2)
        self.assertGreater(results["heldout_affine_max"], 5.9)

    def test_no_interpolation_across_long_dotted_gap(self):
        position = np.array([0., 1., 2., 3.])
        value = np.array([2., np.nan, 4., 5.])
        result = interp(position, value, np.array([-.2, .5, 2.5]), max_gap=1.1)
        np.testing.assert_allclose(result, [np.nan, np.nan, 4.5], equal_nan=True)

    def test_symmetric_width_changes_markers_not_center(self):
        energy = np.linspace(-8., 8., 161)
        widths = []
        for sigma in (.8, 1.6):
            raw = np.exp(-(energy / sigma)**2 / 2)
            peak, _, center, _, width = lobe(energy, raw, 80)
            self.assertAlmostEqual(peak, 0)
            self.assertAlmostEqual(center, 0)
            widths.append(width)
        self.assertAlmostEqual(widths[1] / widths[0], 2, delta=.01)

    def test_local_contrast_and_resolution(self):
        x = np.arange(-2., 2.01, .2)
        self.assertAlmostEqual(contrast(x, x**2 + 2*x + 8, 0, .6), -.36)
        self.assertTrue(2.1 < resolution() < 2.4)


if __name__ == "__main__":
    unittest.main()
