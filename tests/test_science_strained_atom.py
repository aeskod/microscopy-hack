import unittest
from fractions import Fraction as Q
from math import comb

import numpy as np
from scipy.optimize import brentq

from cascade_science.charge_comparison import KB, contrast, quartet_ceiling, span, split_ceiling
from cascade_science.strained_atom import Quartets, differences, two_sectors


class TwoQuartetsTest(unittest.TestCase):
    def test_exact_trace_in_full_fock_space(self):
        bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).astype(int)
        n = bits.sum(axis=1)-4
        p = bits[:, 4:].sum(axis=1)-bits[:, :4].sum(axis=1)
        for t, u, d, mu in [(1., 0., 0., 1.2), (3.44, 23.095, 2.54, -14.3),
                             (.72, 58.16, 2.46, 84.)]:
            e = .5*u*n*n-d*p
            w = np.exp((mu*n-e)/t)
            w /= w.sum()
            st = Quartets(t, u, d).field(mu)
            self.assertAlmostEqual(st.x, w@n, places=12)
            self.assertAlmostEqual(st.polarization, w@p, places=12)
            self.assertAlmostEqual(st.entropy, -w[w > 0]@np.log(w[w > 0]), places=11)
            self.assertAlmostEqual(st.free, w@e-st.entropy*t, places=11)
            self.assertAlmostEqual(st.variance, w@(n-st.x)**2, places=12)

    def test_ph_and_zero_temperature(self):
        for u in (0., 57.95):
            for d in (0., 1., 4.):
                a = Quartets(1., u, d)
                for x in (0., .2, .7, 2., 3.6):
                    state, hole = a.fixed(x), a.fixed(-x)
                    self.assertAlmostEqual(state.x, x, places=12)
                    self.assertAlmostEqual(state.mu, -hole.mu, places=11)
                    self.assertAlmostEqual(state.free, hole.free, places=11)
                self.assertAlmostEqual(a.fixed(4).entropy, 0.)
                self.assertIsNone(a.fixed(-4).mu)
        for j in range(5):
            for d, g in [(0., comb(8, 4+j)), (3., comb(4, j))]:
                loc = Quartets(.03, 23., d)
                self.assertAlmostEqual(loc.fixed(j).entropy, np.log(g), places=11)
                self.assertAlmostEqual(loc.canonical(j).entropy, np.log(g), places=11)
        self.assertAlmostEqual(Quartets(1., 60., 3.).fixed(.7).mu,
                               two_sectors(.7, 1., 60., 3.), places=11)

    def test_legendre_and_maxwell_relations(self):
        t, h, u, d = 3., .00001, 23., 2.45
        for x in (-1., .7, 2.1, 3.94):
            a = Quartets(t, u, d)
            now = a.fixed(x)
            left, right = a.fixed(x-h), a.fixed(x+h)
            cold, hot = [Quartets(t+s, u, d).fixed(x) for s in (-h, h)]
            self.assertAlmostEqual((right.free-left.free)/(2*h), now.mu, places=7)
            self.assertAlmostEqual((right.entropy-left.entropy)/(2*h),
                                   -(hot.mu-cold.mu)/(2*h), places=7)
            self.assertAlmostEqual(-(hot.free-cold.free)/(2*h), now.entropy, places=7)
            self.assertAlmostEqual(2*h/(right.mu-left.mu), now.variance/t, places=7)

    def test_invalid(self):
        for x in (5, np.inf, np.nan):
            with self.assertRaises(ValueError):
                Quartets(1., 23., 0.).fixed(x)
        with self.assertRaises(ValueError):
            two_sectors(1., 1., 23., 3.)
        with self.assertRaises(ValueError):
            Quartets(-1, 0., 0.)


class ComparisonTest(unittest.TestCase):
    def test_variable_curvatures(self):
        rng = np.random.default_rng(621247)
        k = np.arange(-4, 5)
        t = Q('2.753')
        for j in (-4, -3, 0, 2, 3):
            for gap in (Q(0), Q(3), Q(14)):
                x, y = Q('.18'), Q('.74')
                lower, upper = map(float, span(x, y, t, gap, j+4, 4-j).fractions())
                for r in range(7):
                    slopes = np.cumsum(float(gap)+r*rng.random(8))
                    f = np.r_[0, np.cumsum(slopes)]

                    def tilt(z):
                        def residual(mu):
                            a = (mu*k-f)/float(t)
                            return (k-j-float(z))@np.exp(a-a.max())
                        return brentq(residual, -1000., 1000.)

                    step = tilt(y)-tilt(x)
                    self.assertGreaterEqual(step+1.e-11, lower)
                    self.assertLessEqual(step-1.e-11, upper)
                    if not r:
                        self.assertAlmostEqual(step, lower, places=10)

    def test_contrasts_and_ceiling(self):
        a, b, u = KB*Q("11.40675"), KB*Q("40.75045"), Q('23.095')
        canonical, coarse = quartet_ceiling(a, b, u)
        self.assertAlmostEqual(float(canonical.fractions()[1]), np.log(32/27))
        fine = float(split_ceiling(a, b, u, 64))
        self.assertLess(fine, float(coarse.fractions()[1]))
        self.assertLess(fine, .23)
        self.assertGreater(fine, .17)
        x, w = (Q('.1'), Q('.3'), Q('.5')), (1, -2, 1)
        l, h = map(float, contrast(x, w, a, b, u).fractions())
        self.assertTrue(-1.32 < l < h < -.9)
        for d in [0., 1., 2.54, 3.6, 5., 10., 15., 50.]:
            s = differences(float(a), float(b), float(u), d)
            self.assertLess(np.diff(s, 2)[0], fine)
            y = [sum(weight*Quartets(float(t), float(u), d).fixed(float(k)).mu
                     for weight, k in zip(w, x, strict=True)) for t in (a, b)]
            self.assertTrue(l <= y[1]-y[0] <= h)
        with self.assertRaises(ValueError):
            contrast(x, (2, -2, 1), a, b, u)
        with self.assertRaises(ValueError):
            span(x[1], x[0], a, u)


if __name__ == "__main__":
    unittest.main()
