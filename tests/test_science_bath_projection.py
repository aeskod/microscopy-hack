import unittest
from fractions import Fraction as Q

import numpy as np

from cascade_science.bath_projection import delta, estimate, geometric, greedy, matrix_rule, rational
from cascade_science.ipt_box import SCALE
from cascade_science.thermal_distance import distance, measure, squared


BATH = measure((Q(str(x)), Q(2+abs(i), 25))
               for i, x in enumerate((-8., -5., -4., -3., -.5, -.1, 0., .2, .7, .8, 1.25, 5., 12., 18.)))


class ThermalCertificateTest(unittest.TestCase):
    def test_identity_and_constant(self):
        # K(0,t)=1/2. Both quadratic forms and the L1 bound are analytic.
        a, b = squared(3, [(0, 3)], [(0, 1)])
        for part, exact in ((a, Q(1)), (b, Q(1, 6))):
            self.assertLessEqual(part.a, exact*SCALE)
            self.assertGreaterEqual(part.b, exact*SCALE)
        self.assertEqual(distance(3, [(0, 3)], [(0, 1)]).weighted, 3)
        self.assertEqual(distance(3, BATH, BATH[::-1]).weighted, 0)
        with self.assertRaises(ValueError):
            distance(3, [(0, -1)], BATH)

    def test_gram_near_resonance_and_large_energies(self):
        batch = measure([("-1.5", "0.7"), ("1.500000000000000001", "1.2"), (100000, 9)])
        alt = measure([(3, 1), (-100000, 1)])
        a, b = squared(3, batch, alt)
        # Independent fixed-time scalar evaluation.
        from scipy.integrate import quad

        def kernel(t):
            y = 0.
            for rows, sign in ((batch, 1), (alt, -1)):
                for x, w in rows:
                    x = float(x)
                    y += sign*float(w)*np.exp(-3*abs(x)*(t if x > 0 else 1-t))/(1+np.exp(-3*abs(x)))
            return y

        for part, w in [(a, lambda t: 1.), (b, lambda t: t*(1-t))]:
            val, _ = quad(lambda t: kernel(t)**2*w(t), 0, 1,
                          points=[.0003, .9997], epsabs=1.e-13, epsrel=1.e-12)
            self.assertAlmostEqual(val, part.b/SCALE, places=12)
        bounds = distance(3, batch, alt)
        self.assertLess(estimate(3, batch, alt, degree=48), float(bounds.weighted))

    def test_double_interpolation_and_positivity(self):
        support = [.85, 2., 2., 8.]
        for preserve in (False, True):
            reduced = rational(BATH, support, preserve)
            self.assertEqual(len(reduced), 8+int(preserve))
            self.assertGreater(min(v for _, v in reduced), 0)
            if preserve:
                self.assertEqual(sum(w for e, w in reduced), sum(w for e, w in BATH))
            for y in set(support):
                for j in range(1, 1+2*support.count(y)):
                    def integral(rule):
                        return sum(float(w)/(1j*y-float(e))**j for e, w in rule)
                    self.assertLess(abs(integral(BATH)-integral(reduced)), 2.e-12)
            y = np.geomspace(.001, 1.e4, 512)
            a = np.array(support)[:, None]
            bound = 2*float(sum(w for _, w in BATH))/y*np.prod(((y-a)/(y+a))**2, axis=0)
            true = abs(delta(BATH, 1j*y)-delta(reduced, 1j*y))
            self.assertTrue(np.all(true <= bound+3.e-12))
        self.assertEqual(rational(BATH, [2.]*7), BATH)

    def test_dyadic_and_adaptive(self):
        a = geometric(BATH, 1, 2)
        for j in range(4):
            f = lambda table: sum(float(x)**j*float(v) for x, v in table)
            self.assertAlmostEqual(f(a), f(BATH), places=9)
        self.assertEqual(max(e for e, w in geometric(BATH, 1, 2, clip=2)), 4)
        proposals = list(greedy(BATH, 2, 4))
        self.assertEqual(len(proposals), 4)
        self.assertLess(distance(2, BATH, proposals[-1][1]).weighted, distance(2, BATH, proposals[0][1]).weighted)
        with self.assertRaises(ValueError):
            rational(BATH, [-1.])

    def test_matrix_rank_drop(self):
        x = np.arange(3, dtype=float)

        def result(eps, mix=0.):
            w = np.column_stack((np.ones(3), eps*x*x))
            t = np.r_[x, -1., -1., 1., 1.]
            v = np.vstack((np.sqrt(1-mix)*w, np.sqrt(mix)*np.tile(np.eye(2), (2, 1))))
            e, b = matrix_rule(t, v, [1.])
            return len(e), b.conj().T@(b/(2j-e)[:, None])

        n, first = result(0.)
        m, second = result(1.e-6)
        self.assertEqual((n, m), (2, 3))
        self.assertGreater(abs(first[0, 0]-second[0, 0]), 1.e-5)
        n, first = result(0., .01)
        m, second = result(1.e-6, .01)
        self.assertEqual((n, m), (4, 4))
        np.testing.assert_allclose(first, second, atol=5.e-6)

    def test_complex_matrix_interpolation(self):
        rng = np.random.default_rng(87190)
        x = rng.normal(size=32)
        w = rng.normal(size=(32, 2))+1j*rng.normal(size=(32, 2))
        e, v = matrix_rule(x, w, [.8, 2., 2.])
        self.assertEqual(len(e), 12)
        self.assertGreater(min(np.linalg.eigvalsh(w.conj().T@w-v.conj().T@v)), -1.e-11)
        for a, k in ((.8, 2), (2., 4)):
            for j in range(1, k+1):
                lhs = w.conj().T@(w/(1j*a-x[:, None])**j)
                rhs = v.conj().T@(v/(1j*a-e[:, None])**j)
                np.testing.assert_allclose(lhs, rhs, atol=2.e-11, rtol=0)
