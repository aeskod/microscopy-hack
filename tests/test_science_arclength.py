"""Simple normal forms with known tangent, curvature and singularities."""
import unittest

import numpy as np

from cascade_science.arclength import advance, extremum, factor, fold_diagnostics, intersect, unit


class NormalForm:
    def __init__(self, point):
        x, y, a = point
        self.r = np.array([x*x+a/3-2, y-2*x])
        self.j = np.array([[2*x, 0., 1/3], [-2., 1., 0.]])

    def matrix(self):
        return self.j


class Arc(unittest.TestCase):
    def setUp(self):
        self.p = intersect(NormalForm, np.array([-.4, -.7, 5.62]), np.array([0., 0., 1.]))

    def test_arc_and_turn(self):
        p = self.p
        for i in range(15):
            q = advance(NormalForm, p, .35)
            self.assertGreater(q.tangent@p.tangent, .75)
            self.assertLess(max(abs(NormalForm(q.y).r)), 4.e-10)
            if q.tangent[-1] < 0:
                break
            p = q
        turn = extremum(NormalForm, p, q, tol=1.e-13)
        np.testing.assert_allclose(turn.y, [0., 0., 6.], atol=1.e-10)
        d, v, w = fold_diagnostics(NormalForm, turn, scale=3.)
        self.assertAlmostEqual(d["transversality"], 1.)
        self.assertAlmostEqual(d["curvature"], -.4)
        self.assertAlmostEqual(d["quadratic_half"], .4)
        self.assertAlmostEqual(d["alignment"], 1.)
        np.testing.assert_allclose(v, unit(np.array([1., 2.])), atol=1.e-11)
        np.testing.assert_allclose(w, [1., 0.], atol=1.e-10)
        self.assertLess(d["smallest"], 1.e-10)
        self.assertAlmostEqual(d["next_sv"], np.sqrt(5.))

    def test_singular_border(self):
        with self.assertRaises(ArithmeticError):
            factor(NormalForm([0., 0., 6.]).matrix(), np.array([0., 0., 1.]))
        with self.assertRaises(ValueError):
            factor(np.eye(2), np.ones(2))

    def test_no_turn(self):
        q = advance(NormalForm, self.p, .1)
        with self.assertRaises(ValueError):
            extremum(NormalForm, self.p, q)
        with self.assertRaises(ValueError):
            advance(NormalForm, self.p, -.1)
        with self.assertRaises(ValueError):
            intersect(NormalForm, q.y, np.zeros(3))
        with self.assertRaises(ArithmeticError):
            advance(NormalForm, self.p, 5., cuts=0, min_cos=.9999)

    def test_zero_quadratic_term(self):
        class Cubic:
            def __init__(self, point):
                x, y, a = point
                self.r = np.array([x**3+a, y])

            def matrix(self):
                return np.array([[0., 0., 1.], [0., 1., 0.]])

        turn = intersect(Cubic, np.zeros(3), np.array([1., 0., 0.]))
        d, _, _ = fold_diagnostics(Cubic, turn)
        self.assertEqual(d["smallest"], 0.)
        self.assertEqual(d["quadratic"], 0.)
        self.assertEqual(d["curvature"], 0.)


if __name__ == "__main__":
    unittest.main()
