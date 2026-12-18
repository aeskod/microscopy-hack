"""Check interpolation geometry and isolation of held-out cascades."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from cascade_matcher.offgrid import interpolate, predict
from scripts.match_offgrid import folds, restricted


def point(theta=1., eps=6., w0w1=.8):
    return dict(theta=theta, eps=eps, w0w1=w0w1)


class OffGridTests(unittest.TestCase):
    def test_nonorthogonal_edge_with_rescaled_templates(self):
        # Input order is Probe rank, distinct from the increasing axis order.
        points = dict(high=point(eps=10.), low=point(eps=6.))
        low, high = np.array([1., 0.]), np.array([.6, .8])
        fit = interpolate(points, [.3 * low + .7 * high, 3 * high, 2 * low])
        self.assertEqual((fit["left"], fit["right"], fit["axis"]), ("low", "high", "eps"))
        self.assertAlmostEqual(fit["weight"], .7)
        self.assertAlmostEqual(fit["similarity"], 1.)
        for method in ("continuous", "joint"):
            self.assertAlmostEqual(fit[method]["eps"], 8.8)

    def test_joint_recovers_three_axes_with_no_diagonals_or_distant_nodes(self):
        points = dict(center=point(), angle=point(theta=1.02), epsilon=point(eps=8.),
                      ratio=point(w0w1=.9), far=point(theta=1.04), diagonal=point(1.02, 8.))
        weights = [.4, .2, .3, .1, 0., 0.]
        fit = interpolate(points, [weights, *np.eye(len(points))])
        self.assertEqual(set(fit["mixture"]), {"center", "angle", "epsilon", "ratio"})
        for k, expected in point(1.004, 6.6, .81).items():
            self.assertAlmostEqual(fit["joint"][k], expected)
        self.assertEqual(fit["axis"], "eps")
        self.assertEqual(fit["continuous"]["theta"], 1.)
        self.assertEqual(fit["continuous"]["w0w1"], .8)

    def test_no_extrapolation_skipped_neighbour_or_degenerate_edge(self):
        points = dict(a=point(), b=point(1.02), c=point(1.04))
        for observed in ([1., 0., .5], [1., -.5, 0.]):
            fit = interpolate(points, [observed, *np.eye(3)])
            self.assertIsNone(fit["axis"])
            self.assertEqual(fit["continuous"], points["a"])
        self.assertIsNone(interpolate(points, np.ones((4, 2)))["axis"])
        for bad in (0., np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "finite nonzero"):
                interpolate(points, [[bad, 0., 0.], *np.eye(3)])

    def test_holdout_keeps_neighbours_and_excludes_labels_and_templates(self):
        points = {str(i): point(1. + i * .02) for i in range(5)}
        points.update(lo=point(1.04, 4.), hi=point(1.04, 8.))
        baseline = SimpleNamespace(index=[dict(name=k, **v) for k, v in points.items()],
                                   cand={k: np.ones((2, 3)) for k in points})
        held = folds(points)
        self.assertCountEqual([name for fold in held for name in fold], ["1", "2", "3"])
        for fold in held:
            engine = restricted(baseline, fold)
            expected = set(points) - fold.keys()
            self.assertEqual(set(engine.names), expected)
            self.assertEqual({r["name"] for r in engine.baseline.index}, expected)
            for name in fold:
                self.assertIn(str(int(name) - 1), engine.names)
                self.assertIn(str(int(name) + 1), engine.names)
            if "2" in fold:
                self.assertCountEqual(fold["2"], ["theta", "eps"])
        self.assertEqual(set(baseline.cand), set(points))
        self.assertEqual(len(baseline.index), len(points))

    @patch("cascade_matcher.offgrid.aligned_maps")
    def test_prediction_strips_metadata_and_other_signals(self, aligned):
        engine = Mock()
        engine.rank.return_value = [SimpleNamespace(name="a", **point())]
        aligned.return_value = np.ones((2, 3))
        sample = dict(gate=[0., 1.], bias=[0.], didv=[[1., 2.]], truth="b", current=np.nan)
        result = predict(engine, sample)
        self.assertEqual(result["discrete"], point())
        self.assertEqual(set(engine.rank.call_args.args[0]), {"bias", "gate", "didv"})
        self.assertEqual(set(aligned.call_args.args[1]), {"bias", "gate", "didv"})
