"""Controls for the template resampling and filling coordinates."""

import unittest

from cascade_hunters._pseudoexp import TheoryCascade
from cascade_hunters.io import mirrored
import numpy as np
from scipy.signal import fftconvolve

from scripts.science_ipt_probe_impact import (
    CHECKPOINTS, ENERGY, FINE_STEP, PREFILTER, attained_axis, match_resolution, prefilter_kernel,
)


class ProbeImpactTests(unittest.TestCase):
    def test_native_grid_identity_and_misalignment(self):
        w = np.arange(-19200, 19201) / 64
        fine = np.broadcast_to((1 + w**2)[None, None], (2, 1, len(w)))
        coarse = np.broadcast_to((1 + ENERGY**2)[None, None], (2, 1, len(ENERGY)))
        np.testing.assert_array_equal(match_resolution(w, fine, FINE_STEP, smooth=False), coarse)
        np.testing.assert_array_equal(match_resolution(ENERGY, coarse, .25, smooth=False), coarse)
        with self.assertRaisesRegex(ValueError, "Unexpected energy grid"):
            match_resolution(w + FINE_STEP, fine, FINE_STEP, smooth=False)

    def test_filter_equals_explicit_interpolation_and_fine_convolution(self):
        fine_axis = np.arange(-19200, 19201) / 64
        k = prefilter_kernel(FINE_STEP)
        for step in (.25, .125, .0625, .03125, .015625):
            with self.subTest(step=step):
                w = np.arange(-300, 300 + step, step)
                spectrum = .35 / (np.pi * ((w - .271)**2 + .35**2))
                fine = np.interp(fine_axis, w, spectrum)
                expected = fftconvolve(fine, k, mode="same")[::16]
                actual = match_resolution(w, np.broadcast_to(spectrum, (2, 1, len(w))), step)
                np.testing.assert_allclose(actual[0, 0, 100:-100], expected[100:-100], atol=1.e-12, rtol=0)
                weights = prefilter_kernel(step)
                offsets = step * (np.arange(len(weights)) - len(weights) // 2)
                np.testing.assert_allclose(weights, weights[::-1], atol=5.e-17, rtol=0)
                self.assertAlmostEqual(weights.sum(), 1.)
                self.assertLess(abs(np.sqrt(weights @ offsets**2) / PREFILTER - 1), .025)

    def test_attained_filling_has_one_neutral_row_and_preserves_support(self):
        self.assertEqual(CHECKPOINTS[-0.0], "nu_+0.00.npz")
        nominal = np.array([0., .1, .2, .4, .7])
        reached = np.array([-.0001, .102, .32, .33, .71])
        axis, rejected = attained_axis(nominal, reached)
        np.testing.assert_array_equal(axis, [0, .102, .2, .33, .7])
        self.assertEqual(rejected, 1)
        f = np.arange(15).reshape(5, 3)
        c = mirrored(TheoryCascade(np.array([-1., 0., 1.]), axis, f, f.copy()))
        np.testing.assert_array_equal(c.Af[c.nu == 0], f[:1])
        np.testing.assert_array_equal(c.Af[c.nu == -.102], f[1:2, ::-1])
        np.testing.assert_array_equal(c.nu[[0, -1]], [-.7, .7])


if __name__ == "__main__":
    unittest.main()
