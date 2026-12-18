"""Checks for the Wong fixed-current setpoint diagnostic."""

from dataclasses import replace
from unittest import TestCase

import numpy as np

from cascade_science.forward import Nuisance, TheoryGrid, render
from cascade_science.setpoint import templates


class SetpointTests(TestCase):
    def setUp(self):
        nu = np.arange(-40, 41) / 10
        w = np.arange(-140, 140.25, 0.25)
        self.intercept = np.stack((3 + 0.2 * nu, 4 - 0.3 * nu))
        self.slope = np.stack((0.006 + 0.001 * nu, -0.009 + 0.0005 * nu))
        af = (self.intercept[..., None] + self.slope[..., None] * w).astype(np.float32)
        self.theory = TheoryGrid((), w, nu, af, np.zeros_like(af),
                                 np.ones(af.shape[:2], dtype=bool), ())
        self.nu = nu[7:-7]
        self.nuisance = Nuisance(sigma_e_mv=0, sigma_nu=0)

    def test_independent_normalization_of_each_model_and_filling(self):
        result = templates(self.theory, self.nu, self.nuisance)
        self.assertEqual(result.keys(), {"raw", "set100", "set75"})
        self.assertEqual(result["raw"].shape, (2, 67, 73))
        direct = render(self.theory, self.nu, np.arange(-36., 37.), self.nuisance)
        np.testing.assert_array_equal(result["raw"], direct)
        for name, bias in (("set100", -100), ("set75", -75)):
            interval = np.arange(bias, 1, dtype=float)
            current = render(self.theory, self.nu, interval, self.nuisance)
            expected_mean = self.intercept[:, 7:-7] + self.slope[:, 7:-7] * bias / 2
            np.testing.assert_allclose(result[name], direct / expected_mean[..., None],
                                       rtol=2e-7)
            gain = result[name][..., 0] / direct[..., 0]
            integrated = np.trapezoid(current * gain[..., None], x=interval, axis=-1)
            np.testing.assert_allclose(integrated, -bias, rtol=2e-7)

    def test_normalization_includes_tip_gating_and_missing_rows(self):
        self.theory.present[1, (self.theory.nu >= 1.7) & (self.theory.nu <= 1.9)] = False
        nuisance = replace(self.nuisance, tip_nu_per_mv=0.004, sigma_nu=0.12,
                           sigma_e_mv=3, bias_offset_mv=1.5, bias_scale=0.96)
        result = templates(self.theory, self.nu, nuisance)
        for name, bias in (("set100", -100), ("set75", -75)):
            interval = np.arange(bias, 1, dtype=float)
            wide = render(self.theory, self.nu, interval, nuisance)
            mean = np.trapezoid(wide.astype(float), x=interval, axis=-1) / -bias
            np.testing.assert_allclose(result[name], result["raw"] / mean[..., None])

    def test_rejects_invalid_normalization_inputs(self):
        keep = np.abs(self.theory.w) <= 80
        narrow = replace(self.theory, w=self.theory.w[keep], af=self.theory.af[..., keep],
                         ac=self.theory.ac[..., keep])
        with self.assertRaisesRegex(ValueError, "outside the padded theory grid"):
            templates(narrow, self.nu, self.nuisance)
        with self.assertRaisesRegex(ValueError, "positive.*-100 mV"):
            templates(replace(self.theory, af=-self.theory.af), self.nu, self.nuisance)
        with self.assertRaisesRegex(ValueError, "positive scales"):
            templates(self.theory, self.nu, replace(self.nuisance, bias_scale=0))
        with self.assertRaisesRegex(ValueError, "finite fillings"):
            templates(self.theory, [float("nan")], self.nuisance)
