from fractions import Fraction as F
from unittest import TestCase

from science_ipt_weights_blind import SIMPLEX, clip, geometry, interval_difference, scores, solve


class WeightsBlindTests(TestCase):
    def test_boundary_is_retained(self):
        edge = clip(SIMPLEX, (-1, 0, 0))
        self.assertEqual(edge, SIMPLEX[1:])
        self.assertEqual(clip(edge, (0, -1, 0)), SIMPLEX[2:])
        self.assertEqual(clip(SIMPLEX, (0, 0, 0)), SIMPLEX)

    def test_pairwise_exclusions_can_eliminate_all_weights(self):
        cuts = [("x", (), (1, -2, -2)), ("y", (), (-2, 1, 1))]
        self.assertTrue(all(geometry([cut])[0] for cut in cuts))
        self.assertFalse(geometry(cuts)[0])

    def test_searches_true_and_competing_branches(self):
        true_low = ((10, False, (F(2), F(2), F(2))),)
        true_high = ((11, False, (F(0), F(3), F(3))),)
        other_low = ((1, False, (F(1), F(1), F(1))),)
        other_high = ((2, False, (F(5), F(0), F(0))),)
        result = solve({"true": [true_low, true_high], "other": [other_low, other_high]},
                       "true", [(F(0), F(0), F(0))])
        self.assertEqual(result["strict_paths"], 1)
        self.assertEqual(result["witness"][1], (11,))
        self.assertEqual(result["certificates"][0][0], (10,))

    def test_affine_calibration_removes_exact_line(self):
        roots = [(i, False, (F(3*i+2), F(2), F(1))) for i in range(5)]
        target = [(F(0), F(0), F(0))]*5
        self.assertEqual(scores(roots, target, "affine"), (0, 20, 5))
        self.assertEqual(scores(roots, target, "L1"), (40, 10, 5))

    def test_interval_bound_is_sharp_for_independent_coordinates(self):
        original = [(0, False, (F(0), F(1), F(2)))]
        competitor = [(1, False, (F(2), F(0), F(2)))]
        target = [(F(0), F(0), F(0))]
        radius = (F(1, 4), F(1, 2), F(3, 4))
        true_score, other_score = (scores(r, target, "L2") for r in (original, competitor))
        upper = interval_difference(original, competitor, true_score, other_score, [radius])
        worst_target = [(-radius[0], radius[1], F(0))]
        a, b = (scores(r, worst_target, "L2") for r in (original, competitor))
        self.assertEqual(upper, tuple(y-x for x, y in zip(a, b, strict=True)))
