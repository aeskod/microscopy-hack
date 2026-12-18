import unittest

import numpy as np

from cascade_science.cause import Fit, folds, oracle_fit, outer_slope, summarize
from cascade_science.experiment import BIAS, NU
from cascade_science.forward import V_CNP, V_PER_NU
from scripts.science_cause_mirror import reflected, score
from scripts.science_cause_controls import trend_controls
from scripts.science_cause_transfer import transfer


class CauseTests(unittest.TestCase):
    def test_buffer_and_matching_sides(self):
        seen = np.zeros(NU.size, int)
        for train, test in folds(NU):
            np.testing.assert_array_equal(test, test[::-1])
            self.assertFalse(np.any(train & test))
            separation = np.min(abs(NU[train, None] - NU[test]))
            self.assertGreaterEqual(separation * V_PER_NU, 2.)
            self.assertAlmostEqual(separation, 0.3)
            seen += test
        np.testing.assert_array_equal(seen, 1)

    def test_auxiliary_current_units_and_support(self):
        bias = np.arange(-70., 71.)
        current = np.array([3., 12.])[:, None]*bias/1000 + 0.1
        current[:, abs(bias) < 45] = np.nan
        for interval in ((45, 70), (-70, -45)):
            np.testing.assert_allclose(outer_slope(current, bias, *interval), [3, 12])
        with self.assertRaises(ValueError):
            outer_slope(current, bias, 36, 70)

    def test_partial_regression_against_explicit_joint_fit(self):
        rng = np.random.default_rng(348)
        train, _ = next(folds(NU))
        design = np.column_stack([np.ones_like(NU), NU, NU**2])
        x = rng.normal(size=(3, NU.size, 5))
        y = design @ rng.normal(size=(3, 5)) + 1.7*x[1] + rng.normal(size=x.shape[1:])*0.1
        fit = Fit(y, train, design)
        fit.update(x, 2)
        matrix = np.column_stack([np.kron(design, np.eye(5)), x[1].ravel()])
        rows = np.repeat(train, 5)
        coef = np.linalg.lstsq(matrix[rows], y.ravel()[rows], rcond=None)[0]
        self.assertEqual(fit.index[:2], (2, 1))
        self.assertAlmostEqual(fit.index[-1], coef[-1])
        np.testing.assert_allclose(fit.prediction.ravel(), matrix @ coef, atol=1e-12)
        y[~train] = 1e9
        repeat = Fit(y, train, design)
        repeat.update(x, 2)
        self.assertEqual(repeat.index, fit.index)
        np.testing.assert_array_equal(repeat.prediction, fit.prediction)

    def test_oracle_removes_positive_gain_and_offset_but_rejects_reversal(self):
        x = np.arange(28.).reshape(4, 7)
        y = x * np.arange(1, 5)[:, None] - np.arange(4)[:, None]
        i, loss, pred = oracle_fit(np.stack([-x, x, x*0]), y)
        self.assertEqual(i, 1)
        self.assertAlmostEqual(loss, 0)
        np.testing.assert_allclose(pred, y)
        fit = Fit(y, np.ones(4, bool))
        fit.update(-x[None], 0)
        self.assertEqual(fit.index[-1], 0)
        np.testing.assert_allclose(fit.prediction, y.mean())

    def test_orthogonal_errors(self):
        y = np.cos(NU[:, None] * BIAS) + NU[:, None]
        result = summarize(y, np.broadcast_to(NU[:, None], y.shape), NU, BIAS)
        self.assertAlmostEqual(result["rmse"]**2, result["mean_mse"] + result["shape_mse"])
        self.assertAlmostEqual(result["shape_r2"], 0)

    def test_mirror_about_offset_centre_and_nonnegative_gain(self):
        bias = np.arange(-50., 51.)
        gate = np.arange(-40., 41.)
        g, v = 0.4, -1.25
        # Product of two odd coordinates is invariant under simultaneous reflection.
        field = (bias[:, None]-v) * (gate[None, :]-V_CNP-g)
        src = dict(bias=bias, gate=gate, current=field/1000, didv=field)
        nu = np.array([0.3, 1., 3.3])
        expected = (nu[:, None]*V_PER_NU-g) * (BIAS-v)
        actual = reflected(src, nu, BIAS, g, v)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        idx, result = score(2*expected+3, np.stack([-actual, actual]))
        self.assertEqual(idx, 1)
        self.assertAlmostEqual(result["shape_r2"], 1.)

    def test_gate_polynomial_recovered_without_outer_current(self):
        y = NU[:, None]**3 * np.sin(BIAS) + BIAS/20
        scores = trend_controls(y, np.cos(NU))
        self.assertLess(scores["degree_3"]["rmse"], 1e-11)
        self.assertGreater(scores["degree_2"]["rmse"], 1.)

    def test_bias_response_extrapolates_to_unseen_fillings(self):
        nu = NU[NU <= -0.3]
        high = np.sin(BIAS/8 + nu[:, None]) + 2
        low = (1 + 0.25*(BIAS/36)**3) * high + 1
        result = transfer(low, high, nu, BIAS, 3, 0)
        self.assertLess(result["held_out"]["rmse_ns"], 1e-12)
        low[nu >= -1] += 2.
        changed = transfer(low, high, nu, BIAS, 3, 0)
        self.assertEqual(result["near_zero"]["coef"], changed["near_zero"]["coef"])
        self.assertAlmostEqual(changed["near_zero"]["rmse_ns"], 2.)


if __name__ == "__main__":
    unittest.main()
