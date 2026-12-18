import json
import unittest

import numpy as np

from cascade_science.channel_check import _channel_agreement, _shape_agreement
from cascade_science.experiment import BIAS, NU


class ChannelCheckTests(unittest.TestCase):
    def test_lockin_matching_preserves_integrated_units_and_current_offsets(self):
        bias = np.linspace(-60, 60, 6001)
        gate = np.array([-24., -15., -8.])
        v = bias[:, None]
        baseline = np.array([5., 12., 22.])
        cubic = 0.05
        current = (baseline * v + cubic * v**3) / 1000 + np.array([0.4, -0.3, 0.1])
        # A 1 mV RMS lock-in semicircle has variance 0.5 mV².
        didv = baseline + 3 * cubic * (v**2 + 0.5)
        source = {"bias": bias, "gate": gate, "didv": didv, "current": current}
        smoothed = _channel_agreement(source, 1.)
        unsmoothed = _channel_agreement(source, 0.)
        self.assertAlmostEqual(smoothed["gain_integrated_to_measured"], 1., places=6)
        self.assertLess(smoothed["held_out"]["raw"]["rmse_nA"], 2e-7)
        self.assertAlmostEqual(unsmoothed["held_out"]["raw"]["rmse_nA"], 0.0006, places=6)

    def test_held_out_disagreement_does_not_move_calibration(self):
        bias = np.arange(-60., 61.)
        gate = np.array([-24., -15., -8.])
        didv = np.broadcast_to([8., 12., 20.], (bias.size, gate.size))
        current = 1.3 * bias[:, None] * didv / 1000
        source = {"bias": bias, "gate": gate, "didv": didv, "current": current}
        clean = _channel_agreement(source, 1.)
        changed = current + 0.05 * (bias[:, None] >= 44)
        modified = _channel_agreement({**source, "current": changed}, 1.)
        self.assertAlmostEqual(clean["gain_integrated_to_measured"], 1.3)
        self.assertEqual(clean["gain_integrated_to_measured"], modified["gain_integrated_to_measured"])
        self.assertAlmostEqual(clean["held_out"]["calibrated"]["rmse_nA"], 0.)
        self.assertAlmostEqual(modified["held_out"]["calibrated"]["rmse_nA"], 0.025)
        self.assertEqual(modified["held_out"]["points"], 12)

    def test_per_filling_fit_recovers_and_transfers_known_positive_slopes(self):
        nu = NU[NU <= -0.3, None]
        high = 2 * np.sin((BIAS / 7) + nu) + BIAS / 20 + nu
        low = (2 + nu / 3) * high + 10 * nu
        result = _shape_agreement(low, high)
        self.assertLess(result["global_affine"]["r2_within_filling"], 0.98)
        self.assertAlmostEqual(result["per_filling_affine_in_sample"]["r2_within_filling"], 1.)
        pooled = result["held_out_bias_blocks"]["per_filling_affine_pooled"]
        self.assertEqual(pooled["pixels"], low.size)
        self.assertAlmostEqual(pooled["rmse_nS"], 0.)

    def test_constant_target_serializes_undefined_r2_as_null(self):
        low = np.ones((31, BIAS.size))
        result = _shape_agreement(low, low)
        self.assertIsNone(result["per_filling_affine_in_sample"]["r2_within_filling"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
