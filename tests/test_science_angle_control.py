import unittest
from unittest.mock import patch

import numpy as np

from science_ipt_angle_control import distances, panel_measures, recurrent_resets, resample


class AngleControlTests(unittest.TestCase):
    @staticmethod
    def map_with_changes(energy, gate):
        first = np.exp(-((energy + 11) / 3) ** 2)[:, None]
        second = np.exp(-((energy - 12) / 4) ** 2)[:, None]
        strength = np.where(np.searchsorted([.25, .5, .75], gate) % 2, 1.5, .15)
        return first + second * strength

    def test_independent_positive_affine_spectra(self):
        w = np.linspace(-36, 36, 145)
        g = np.linspace(0, 1, 101)
        z = self.map_with_changes(w, g) + g * np.exp(-((w + 12) / 5) ** 2)[:, None]
        transformed = z * np.exp(5 * g) + .1 * g
        for kind in ("linear", "rank"):
            with self.subTest(kind=kind):
                outputs = []
                for zz in (z, transformed):
                    e, s, grid = resample(w, g, zz, 0., "voltage")
                    outputs.append(distances(e, s, grid, kind, 3., .04))
                # Exact rank ties far in the tails can break at floating precision.
                tol = .003 if kind == "rank" else 1.e-12
                np.testing.assert_allclose(outputs[0], outputs[1], atol=tol)

    def test_rigid_translation_is_removed(self):
        e = np.arange(-30., 30.25, .25)
        g = np.linspace(0, 1, 101)
        shifted = e[:, None] - 25 * g
        z = np.exp(-((shifted + 9) / 4)**2) + .2 * np.exp(-((shifted + 3) / 3)**2)
        residual = distances(e, g, z, "linear", 0., .04)
        raw = distances(e, g, z, "linear", 0., .04, allowed_shift=0.)
        self.assertLess(np.nanmax(residual[5:-5]), 1.e-12)
        self.assertGreater(np.nanmedian(raw[5:-5]), .05)

    def test_three_resets_outside_fermi_level(self):
        e = np.arange(-30., 30.25, .25)
        g = np.linspace(0, 1, 101)
        z = self.map_with_changes(e, g)
        reset = recurrent_resets(distances(e, g, z, "linear", 3., .04), .04, "all")
        self.assertGreater(reset["score"], .2)
        locations = sorted(event[0] for event in reset["events"])
        np.testing.assert_allclose(locations, [.25, .5, .75], atol=.02)

    def test_one_abrupt_change_cannot_count_three_times(self):
        drift = np.zeros(101)
        drift[49:53] = 1.
        result = recurrent_resets(drift, .04, "all")
        self.assertEqual(result["score"], 0.)

    def test_native_range_is_kept_when_figure_is_cropped(self):
        w = np.linspace(-36, 36, 145)
        g = np.linspace(-50, 50, 101)
        z = self.map_with_changes(w, (g + 50) / 100)
        with patch("science_ipt_angle_control.measures", return_value=[]) as calculation:
            result = panel_measures(w, g, z, (-40., 30.), has_original_axes=True)
        self.assertIn("native", result)
        self.assertEqual(calculation.call_args_list[0].args[1].size, 71)
        self.assertEqual(calculation.call_args_list[1].args[1].size, 101)


if __name__ == "__main__":
    unittest.main()
