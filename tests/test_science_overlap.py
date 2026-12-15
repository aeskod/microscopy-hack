import unittest

import numpy as np

from cascade_science.overlap import compare_overlap


def _map(bias, gate, gain=1, offset=0):
    surface = 3 + 0.5 * bias[:, None] - 0.6 * gate[None, :] + bias[:, None] * gate[None, :] / 4
    return {"bias": bias, "gate": gate, "didv": gain * surface + offset, "current": surface / 12}


class OverlapTests(unittest.TestCase):
    def setUp(self):
        self.low = _map(np.linspace(-8, 8, 33), np.linspace(-6, 6, 13), gain=1.5, offset=2)
        self.high = _map(np.linspace(-7, 9, 17), np.linspace(-4.2, 4.2, 43))

    def test_remaps_bilinear_surface_and_fits_positive_gain(self):
        summary, arrays = compare_overlap(self.low, self.high)
        self.assertEqual(summary["shared_limits"], {"bias": [-7, 8], "gate": [-4.2, 4.2]})
        self.assertEqual(summary["matched"]["shape"], [7, 4])
        for method in ("native_low", "matched"):
            conductance = summary[method]["didv"]
            self.assertAlmostEqual(conductance["pearson_r"], 1)
            self.assertAlmostEqual(conductance["high_to_low_gain"], 1.5)
            self.assertAlmostEqual(conductance["high_to_low_offset"], 2)
            self.assertAlmostEqual(conductance["rmse_residual"], 0)
            self.assertAlmostEqual(summary[method]["current"]["rmse_raw"], 0)
            expected = _map(arrays[f"{method}_bias"], arrays[f"{method}_gate"])["current"]
            np.testing.assert_allclose(arrays[f"{method}_current_low"], expected, atol=1e-13)

    def test_box_average_filters_gate_aliasing(self):
        self.low["didv"].fill(0)
        self.high["didv"] = np.tile(np.cos(2 * np.pi * self.high["gate"]), (17, 1))
        summary, _ = compare_overlap(self.low, self.high)
        self.assertGreater(summary["native_low"]["didv"]["rmse_raw"], 0.9)
        self.assertLess(summary["matched"]["didv"]["rmse_raw"], 1e-14)

    def test_invalid_map_is_rejected(self):
        self.high["didv"] = self.high["didv"].T
        with self.assertRaisesRegex(ValueError, "finite .* matrix"):
            compare_overlap(self.low, self.high)


if __name__ == "__main__":
    unittest.main()
