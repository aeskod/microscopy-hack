"""Tests for axes, instrumental kernels and the common excluded region."""

from pathlib import Path
from unittest import TestCase

import numpy as np

from cascade_science.fit import affine_fit, score_against, unit_rows
from cascade_science.forward import (Nuisance, TheoryGrid, broadening_kernel,
                                     hypotheses, mask_18, mirror, model_normalized, nearest,
                                     render)


class ForwardTests(TestCase):
    def test_missing_filling_selects_mirrored_neighbors_at_midpoints(self):
        nu = np.array([-3.0, -2.8, -1.9, -1.7, 0.0, 1.7, 1.9, 2.8, 3.0])
        query = np.array([1.8, 2.9, 2.89999, 2.90001])
        expected = np.array([1.7, 2.8, 2.8, 3.0])
        for sign in (-1, 1):
            np.testing.assert_array_equal(nu[nearest(nu, sign * query)], sign * expected)

    def test_mirror_reverses_energy_and_keeps_one_zero(self):
        nu, result = mirror(np.array([0, 1, 2]), np.arange(9).reshape(3, 3))
        np.testing.assert_array_equal(nu, [-2, -1, 0, 1, 2])
        np.testing.assert_array_equal(result, [[8, 7, 6], [5, 4, 3], [0, 1, 2],
                                               [3, 4, 5], [6, 7, 8]])

    def test_lockin_and_thermal_kernel_normalization(self):
        for sigma in (0, 1, 3):
            weights = broadening_kernel(0.25, sigma)
            self.assertAlmostEqual(weights.sum(), 1)
            self.assertTrue((weights >= 0).all())
            np.testing.assert_allclose(weights, weights[::-1], atol=1e-16)

    def test_global_mask_protects_all_profiles_in_toy_library(self):
        nu = np.arange(-40, 41) / 10
        w = np.arange(-80, 80.25, 0.25)
        base = np.broadcast_to(np.arange(1.0, 82.0)[:, None], (81, w.size))
        af = np.stack((base, 2 * base)).astype(np.float32)
        present = np.ones((2, nu.size), dtype=bool)
        present[1, np.abs(nu) == 1.7] = False
        theory = TheoryGrid((), w, nu, af, af * 0, present, (Path("toy"),))
        trial_nu = np.arange(-32, 33) / 10
        bias = np.arange(-25.0, 26.0)
        settings = hypotheses(2, 0)
        mask = mask_18(theory, trial_nu, bias, settings)
        self.assertTrue(mask.any())
        self.assertFalse(mask.all())
        for setting in settings:
            old = render(theory, trial_nu, bias, setting)
            new = render(theory, trial_nu, bias, setting, omit_18=True)
            np.testing.assert_array_equal(old[:, mask], new[:, mask])
            self.assertTrue(np.any(old[:, ~mask] != new[:, ~mask]))

    def test_normalized_constant_conductance_on_both_sides(self):
        bias = np.arange(-6.0, 7.0)
        conductance = (np.arange(1, 5.0)[:, None] + np.zeros(bias.size))
        np.testing.assert_allclose(model_normalized(conductance, bias), 1)

    def test_positive_affine_loss_with_fixed_pixels(self):
        x = np.array([2.0, 1, 5, 4])
        self.assertEqual(affine_fit(x, 2 * x + 3), (2, 3))
        scores = score_against(unit_rows(np.array([x, -x])), unit_rows((2 * x + 3)[None]))
        np.testing.assert_allclose(scores[:, 0], [0, 1], atol=2e-7)
        self.assertEqual(Nuisance().gate_scale, 1)
