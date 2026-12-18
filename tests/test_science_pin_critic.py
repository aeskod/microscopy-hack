from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]/"scripts"), *sys.path]):
    from science_ipt_pin_critic import completed_regions, fixed_region, interpolate_attained


class PinCriticTest(unittest.TestCase):
    def test_attained_does_not_cross_a_missing_row_or_extrapolate(self):
        x = np.arange(5)*.1
        y = x[:, None]
        target = np.array([-.05, .05, .15, .25, .35, .45])
        known = np.array([True, True, False, True, True])
        result = interpolate_attained(x, y, known, target)[:, 0]
        np.testing.assert_allclose(result, [np.nan, .05, np.nan, np.nan, .35, np.nan])
        x[3] = 0
        self.assertTrue(np.isnan(interpolate_attained(x, y, known, target)).all())

    def test_same_spectral_map_can_have_window_or_plateau_reset(self):
        x = np.arange(2, 22)*.1
        flags = (x >= .6) & (x <= .9)
        excess = np.zeros(len(x)-1)
        excess[7] = 2.0
        excess[11] = 2.5
        all_present = np.ones(len(x), bool)
        land = SimpleNamespace(x=x, pinned={"main": flags}, features=SimpleNamespace(excess=excess))
        fixed = fixed_region(land, all_present, k=1, shift=0, half=.5, fwhm=2.)
        attached = completed_regions(land, all_present, fwhm=2.)[1]
        self.assertAlmostEqual(fixed["j"], 1.35)
        self.assertAlmostEqual(attached["j"], .95)
        self.assertAlmostEqual(fixed["pin"], .4)
        self.assertAlmostEqual(attached["pin"], .3)

    def test_missing_outside_plateau_censors_completion(self):
        x = np.arange(2, 22)*.1
        flags = (x >= .6) & (x <= .9)
        use = np.ones(len(x), bool)
        use[8] = False
        land = SimpleNamespace(x=x, pinned={"main": flags},
                               features=SimpleNamespace(excess=np.zeros(len(x)-1)))
        self.assertFalse(completed_regions(land, use, fwhm=2.)[1]["complete"])


if __name__ == "__main__":
    unittest.main()
