"""Checks for sign-independent spectral shifts and missing filling points."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]/"scripts"), *sys.path]):
    from science_ipt_pin_independent import compare, pinning, resets, ridge_tracks


class PinIndependentTest(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(10)*.1
        self.w = np.arange(-30, 30.5, .5)
        self.valid = np.ones(len(self.x), dtype=bool)

    def test_pin_segments_do_not_cross_absent_row(self):
        y = np.exp(-.5*(self.w/3)**2)*np.ones((len(self.x), 1))
        self.valid[4] = False
        tracks = ridge_tracks(self.w, y, self.valid, .1, .05)
        result = pinning(self.x, self.valid, tracks, 2.5)
        self.assertEqual(len(result["spans"]), 2)
        self.assertAlmostEqual(result["longest"], .4)
        self.assertAlmostEqual(result["total"], .7)
        self.assertTrue(result["spans"][0]["censored_end"])
        self.assertTrue(result["spans"][1]["censored_start"])

    def test_reset_magnitude_ignores_energy_sign_and_scaling(self):
        centers = np.where(self.x < .45, -4, 3)
        y = np.exp(-.5*((self.w-centers[:, None])/3)**2)
        peaks, scores = resets(self.x, self.w, y, self.valid, 30, .015)
        scaled = y[:, ::-1]*(1.+self.x[:, None])
        mirror_peaks, mirror_scores = resets(self.x, self.w, scaled, self.valid, 30, .015)
        self.assertEqual(len(peaks), 1)
        self.assertAlmostEqual(peaks[0]["x"], .45)
        self.assertEqual(mirror_peaks[0]["x"], peaks[0]["x"])
        np.testing.assert_allclose(scores, mirror_scores, atol=1e-12)

    def test_variable_shift_fails_held_out_prediction(self):
        self.assertEqual(compare([.5, 1.5, 2.5], [.7, 1.7, 2.7])["test"], "pass")
        self.assertEqual(compare([.5, 1.5, 2.5], [.7, 1.7, 2.9])["test"], "shift")


if __name__ == "__main__":
    unittest.main()
