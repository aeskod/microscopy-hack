import unittest
from fractions import Fraction as Q

import numpy as np

from cascade_science.charge_shape import (Support, check_lp, curvature_bounds,
                                           independent_edges, minimax)
from cascade_science.entropy_contrast import Curve, ExactLine, oriented, steps
from cascade_science.strained_atom import Quartets


class ChargeShapeTest(unittest.TestCase):
    def test_primitive_and_signed_entropy(self):
        x = np.arange(-10, 10+1)/5
        cold, hot = (Curve(t, x, np.full_like(x, d), True) for t, d in [(10., 1.), (20., 2.)])
        g, h = ExactLine(cold), ExactLine(hot)
        for sign in (-1, 1):
            self.assertEqual(oriented(g, h, Q(".7"), sign), Q(".7"))
            first, second = steps(g, h, 2, sign)
            self.assertEqual(first*(h.t-g.t), -Q(1, 2))
            self.assertEqual(second, 3*first)
        c = Curve(5., x, 2*x+7)
        d = ExactLine(c)
        self.assertEqual(d.relative(Q("-.9")), -Q(9, 5))
        self.assertEqual(d.relative(Q("-1.23"), True), Q("1.5129"))
        with self.assertRaises(ValueError):
            c.relative(-1.99, origin=-.1)

    def test_independent_primitives(self):
        rng = np.random.default_rng(8121)
        x = np.sort(rng.uniform(-2., 4., 300))
        for derivative in (True, False):
            c = Curve(20., x, rng.normal(size=len(x)), derivative)
            line = ExactLine(c)
            for k in (True, False):
                for point in (Q(-1), Q(0), Q(23, 20), 2):
                    self.assertAlmostEqual(float(line.relative(point, k)),
                                           float(c.relative(float(point), integrate=k)), places=11)

    def test_affine_recovery_and_extremum(self):
        xs = list(map(Q, [1, 2, 3]))
        v = list(map(Q, [3, 9, 11]))
        band = [Support(Q(0), Q(0))]*2
        sol = minimax(xs, v, band)
        self.assertEqual(sol.error, 1)
        self.assertEqual(sol.slope, 4)
        self.assertEqual(list(sol.closest), [4, 8, 12])
        check_lp(xs, v, band, sol)

    def test_exact_dual_and_lp(self):
        rng = np.random.default_rng(48)
        for length in (3, 6, 9, 15):
            x = list(map(Q, np.cumsum(rng.integers(1, 12, size=length)).tolist()))
            for _ in range(4):
                y = list(map(Q, rng.integers(-10, 11, size=length).tolist()))
                limits = [Support(*map(Q, sorted(r))) for r in
                          rng.integers(-5, 6, size=(length-1, 2)).tolist()]
                f = minimax(x, y, limits)
                check_lp(x, y, limits, f)
                self.assertEqual(f.error, max(abs(a-b) for a, b in zip(y, f.closest, strict=True)))
                for i, b in enumerate(limits):
                    dx = f.closest[i+1]-f.closest[i]-f.slope*(x[i+1]-x[i])
                    self.assertTrue(b.lo <= dx <= b.hi)
                v = [a+7*(-p+2) for p, a in zip(x, y, strict=True)]
                self.assertEqual(minimax(x, v, limits).error, f.error)

    def test_worst_case_registration(self):
        xs = tuple(Q(i, 10) for i in (1, 3, 5))
        cfg = dict(shift=Q(".04"), stretch=Q(".02"), bins=(4, 3))
        t, u = Q(3), Q(23)
        k = curvature_bounds(xs, t, u, **cfg)
        point = curvature_bounds(xs, t, u)
        self.assertTrue(k.lo < point.lo < point.hi < k.hi)
        edges = independent_edges(xs, t, u, **cfg)
        for shift in (-.04, -.02, 0., .04):
            for scale in (.98, 1., 1.02):
                f = Quartets(3., 23., 2.23)
                mu = [f.fixed(shift+scale*float(x)).mu for x in xs]
                self.assertLess(float(k.lo), np.diff(mu, 2)[0])
                self.assertGreater(float(k.hi), np.diff(mu, 2)[0])
                for v, b in zip(np.diff(mu), edges, strict=True):
                    self.assertTrue(float(b.lo) < v < float(b.hi))
        with self.assertRaises(ValueError):
            curvature_bounds(xs, t, u, shift=Q(".1"))


if __name__ == "__main__":
    unittest.main()
