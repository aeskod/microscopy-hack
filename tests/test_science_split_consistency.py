import unittest
from unittest.mock import patch

import numpy as np

from cascade_science.forward import GridPoint
from cascade_science.split_consistency import (JointSearch, controls, pairs, side_masks,
                                               simulate)


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.nu = np.array([-1, 0, 1])
        self.bias = np.arange(-2., 3.)
        self.masks = side_masks(self.nu, self.bias)

    def test_window_and_mask(self):
        nu = np.arange(-34, 35) / 10
        bias = np.arange(-37., 38.)
        keep = np.abs(nu[:, None]) != 1.8
        e, h = side_masks(nu, bias, keep)
        self.assertEqual(e.sum(), 30 * 73)
        np.testing.assert_array_equal(e[::-1], h)
        self.assertFalse((e & h).any())
        self.assertTrue(e[nu == 0.3, 1].all() and h[nu == -3.3, -2].all())

    def test_matches_explicit_products_and_affine_residuals(self):
        rng = np.random.default_rng(35)
        x = rng.normal(size=(5, 4, 3, 5))
        y = rng.normal(size=(7, 3, 5))
        y[:, 0] = 100 * y[:, 0] - 7
        y[:, 1] = np.nan  # outside both masks
        x[:, 0] = 0.1
        scan = JointSearch(y, self.masks)
        scan.update(x[:2], batch=3)
        half = scan.snapshot()
        scan.update(x[2:], batch=3)
        out = scan.snapshot()

        def direct(a, b):
            design = np.column_stack([a, np.ones_like(a)])
            gain, offset = np.linalg.lstsq(design, b, rcond=None)[0]
            pred = gain * a + offset if gain > 0 else b.mean()
            return np.mean((pred - b)**2) / b.var()

        for t, target in enumerate(y):
            losses = np.array([[[direct(z[m], target[m]) for m in self.masks]
                                for z in block] for block in x])
            product = (losses[:, :, None, 0] + losses[:, None, :, 1]) / 2
            for key, expected in (("common", product.diagonal(axis1=1, axis2=2)),
                                  ("split", product)):
                self.assertAlmostEqual(half[key + "_error"][t], expected[:2].min())
                self.assertAlmostEqual(out[key + "_error"][t], expected.min())
                idx = tuple(out[key + "_" + s][t] for s in ("profile", "electron", "hole"))
                self.assertAlmostEqual(product[idx], expected.min())
        np.testing.assert_array_equal(out["common_electron"], out["common_hole"])
        self.assertTrue(np.all(out["delta"] >= 0))

    def test_no_independent_calibrations_or_negative_gain(self):
        y = np.tile(self.bias, (1, 3, 1))
        x = np.stack([y, y])
        x[0, :, 0] *= -1
        x[1, :, 2] *= -1
        scan = JointSearch(y, self.masks)
        scan.update(x)
        out = scan.snapshot()
        self.assertAlmostEqual(out["split_error"][0], 0.5)
        self.assertEqual(out["delta"][0], 0)
        self.assertEqual(out["split_profile"][0], 0)

    def test_known_difference_and_nested_null(self):
        a = np.tile(self.bias, (3, 1))
        b = a**2
        y = np.stack([a, a])
        y[1, 0] = b[0]
        scan = JointSearch(y, self.masks)
        scan.update(np.array([[a, b]]))
        out = scan.snapshot()
        np.testing.assert_allclose(out["split_error"], 0, atol=1e-14)
        np.testing.assert_allclose(out["delta"], [0, 0.5], atol=1e-14)
        np.testing.assert_array_equal(out["split_hole"], [0, 1])
        with self.assertRaises(ValueError):
            JointSearch(np.ones_like(y), self.masks)

    def test_controls_calibrated_separately_with_strict_ties(self):
        rows = [dict(level="wong", group="low")]
        delta = [0.19]
        for level, scale in (("mild", 0.01), ("strong", 0.02)):
            for i in [*range(1, 21), 19, 40]:
                group = "calibrate" if len(rows) % 22 in range(1, 21) else "validate"
                rows.append(dict(level=level, group=group))
                delta.append(i * scale)
        scores = {"delta": np.array(delta), "common_error": np.array(delta),
                  "split_error": np.zeros(len(rows))}
        stats = controls(scores, rows)
        self.assertAlmostEqual(stats["mild"]["threshold"], 0.19)
        self.assertAlmostEqual(stats["strong"]["threshold"], 0.38)
        self.assertEqual(stats["mild"]["at_least_wong"], 2)
        self.assertEqual(stats["strong"]["groups"]["validate"]["alarms"], 1)

    def test_ordered_pairs_change_only_requested_parameter(self):
        points = [GridPoint(str(i), *p) for i, p in enumerate(
            [(1., 4, .7), (1.02, 4, .7), (1.02, 6, .7), (1.02, 6, .9)])]
        self.assertEqual(list(pairs(points, "theta")), [(0, 1), (1, 0)])
        self.assertEqual(list(pairs(points, "eps")), [(1, 2), (2, 1)])
        self.assertEqual(list(pairs(points, "wide")), [(2, 3), (3, 2)])

    def test_one_full_response_and_calibration_per_draw(self):
        def fake_render(theory, nu, bias, setting, model):
            return np.full((1, len(nu), len(bias)), model, dtype=float)

        with patch("cascade_science.split_consistency.render", side_effect=fake_render) as render:
            with patch("cascade_science.pseudo._instrument_response",
                       side_effect=lambda signal, *args: signal) as response:
                y, _ = simulate(None, self.nu, self.bias, "strong", 2, 3, np.random.default_rng(12))
                self.assertIs(render.call_args_list[0].args[3], render.call_args_list[1].args[3])
                response.assert_called_once()
                np.testing.assert_array_equal(y[:, 0], [3, 2, 2])
            a, _ = simulate(None, self.nu, self.bias, "mild", 2, 2, np.random.default_rng(12))
            b, _ = simulate(None, self.nu, self.bias, "mild", 2, 2, np.random.default_rng(12))
            np.testing.assert_array_equal(a, b)
            self.assertEqual(render.call_count, 4)


if __name__ == "__main__":
    unittest.main()
