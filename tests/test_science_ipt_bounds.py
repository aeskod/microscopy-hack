from fractions import Fraction
import unittest

import numpy as np
from scipy.special import expit, zeta

from cascade_science.exact_impurity import solve
from cascade_science.ipt_reference import moment, pair_min
from cascade_science.matsubara_bounds import enclose
from cascade_science.rational_bounds import available, certify, integers, pi_bounds, sqrt_upper, tails
from cascade_science.spectral_bounds import (
    bin_kernel, collision_integral, fermi_secant, integral_limits, pair_headroom, removed,
)
from cascade_science.thermal_filter import design, instrument, midpoint


class Spectra(unittest.TestCase):
    def test_pair_probability(self):
        rng = np.random.default_rng(172)
        charge = np.arange(9)
        for _ in range(50):
            p = rng.dirichlet(.15*np.ones(9))
            n = p @ charge/8
            d = p @ (charge*(charge-1))/56
            self.assertGreaterEqual(d+1e-14, pair_min(n))
            k = min(int(8*n), 7)
            self.assertAlmostEqual((1+k-8*n)*k*(k-1)/56+(8*n-k)*k*(k+1)/56, pair_min(n))
            e = rng.uniform(0, .15)
            a, b = max(0, n-e), min(1, n+e)
            budget = available(Fraction(a), Fraction(b))
            self.assertAlmostEqual(float(budget), pair_headroom(n, e))
            x = np.linspace(a, b)
            self.assertLessEqual(np.max(x*x-pair_min(x)), float(budget)+1e-14)

    def test_minimum_on_closed_boxes(self):
        centers = np.linspace(-7, 7, 20)
        beta = 1.734
        for h in [0., .075, 1.4, 6.]:
            minimum = bin_kernel(centers, beta, h)
            for s in np.linspace(-h, h, 11):
                for t in np.linspace(-h, h, 11):
                    trial = fermi_secant(centers[:, None]+s, centers[None, :]+t, beta)
                    self.assertLessEqual((minimum-trial).max(), 1e-12)
        self.assertAlmostEqual(float(fermi_secant(0., 0., beta)), beta/4)
        self.assertAlmostEqual(float(fermi_secant(-1., 1., beta)), (expit(beta)-.5))

    def test_deletion_and_relocation(self):
        w = np.array([[.05, .6, .35]])
        cost = np.array([[10., 2., 5.]])
        self.assertAlmostEqual(removed(w, cost, .2)[0], .5 + .15*5)
        edges = np.arange(-1.5, 2.)
        center = edges[:-1]+.5
        a, s = w, cost
        beta = 2.
        k = bin_kernel(center, beta, .5)
        bounds = list(integral_limits(edges, a, s, k, beta, 20., [0., .08, .15]))
        self.assertTrue(np.all(np.diff([b[4][0] for b in bounds]) <= 0))
        rng = np.random.default_rng(618)
        for _ in range(30):
            wa, ws = (v*(1-rng.uniform(0, .08, v.shape)) for v in (a, s))
            x, y = (center+rng.uniform(-.5, .5, 3) for _ in range(2))
            exact = collision_integral(wa, ws, fermi_secant(x[:, None], y[None, :], beta))
            self.assertLessEqual(bounds[1][4][0], exact[0])
            n = (wa @ expit(-beta*x))[0] + (1-wa.sum())*rng.random()
            self.assertLessEqual(bounds[1][2][0], n)
            self.assertGreaterEqual(bounds[1][3][0], n)
        with self.assertRaises(ValueError):
            collision_integral(-a, s, k)


class Witnesses(unittest.TestCase):
    def test_released_parameter_witness(self):
        # New imaginary-axis calculation, 1.06 degrees, eps=6, nu=3.3.
        data = dict(size=256, occ=163085408777915, tr=-5113888086706738038976285,
                    ga=852000138163764, sa=709141634215, gi=-700893033765, si=-557235271)
        result = certify(data, Fraction(4505353749043757, 4503599627370496),
                         Fraction(2046323080686469, 35184372088832),
                         Fraction(676195578121337, 4398046511104))
        self.assertEqual(result, ("pair", -199543835378))

    def test_rational_outward_rounding(self):
        pi = Fraction("3.141592653589793238462643383279502884")
        lo, hi = pi_bounds()
        self.assertTrue(lo < pi < hi)
        self.assertGreaterEqual(sqrt_upper(Fraction(3, 7))**2, Fraction(3, 7))
        for length in (1, 32, 512):
            lo, hi, third = tails(length, Fraction(7, 3))
            beta = 7/3
            exact = [2/beta*(beta/(2*np.pi))**r*zeta(r, length+.5) for r in [2, 3]]
            self.assertTrue(lo < exact[0] < hi and exact[1] < third)

    def test_compatible_exact_impurities(self):
        for mu, v, beta in [(0., 0., 1.), (78., 2., 1.), (153., 12., .1)]:
            u = 58.16
            ref = solve(8, beta, u, mu, -3., v)
            z = 1j*(2*np.arange(128)+1)*np.pi/beta
            g, s = ref.green(z), ref.sigma(z)
            for length in (32, 128):
                with self.subTest(mu=mu, length=length):
                    a, b = g[:length], s[:length]
                    box = enclose(a, b, beta, u, mu, v*v, 1.e-10, 1.e-7)
                    self.assertFalse(box.reason)
                    self.assertTrue(box.n_min <= ref.n <= box.n_max)
                    self.assertTrue(box.s_min <= moment(ref.n, ref.pair, u) <= box.s_max)
                    self.assertTrue(box.trace_min <= 7*u*(ref.pair-ref.n**2) <= box.trace_max)
                    self.assertFalse(certify(integers(a, b), beta, u, mu)[0])

    def test_incompatible_inputs(self):
        z = 1j*(2*np.arange(256)+1)*np.pi
        self.assertEqual(certify(integers(2/z, 0/z), 1, 1, 0)[0], "mass")
        # Two causal functions separately, but together they assign too much
        # interaction energy to the atom. D_min(1/2) = 3/14.
        g, s = z/(z*z-1), 11.35/z
        data = integers(g, s)
        bad = certify(data, 1, 10, 0)
        self.assertEqual(bad[0], "pair")
        self.assertLess(bad[1], 0)
        self.assertEqual(enclose(g, s, 1, 10, 0, 0).reason, "pair")
        self.assertFalse(certify(data, 1, 10, 0, eg=1, es=18)[0])
        with self.assertRaises(ValueError):
            integers(g[:-1], s)


class ThermalFilter(unittest.TestCase):
    def test_midpoint_with_unknown_tail(self):
        for beta in [.1, 1., 4.]:
            x = np.r_[0., np.geomspace(.001, 1.e6, 400)]
            g = 1/(1j*np.pi*(2*np.arange(32)+1)/beta-x[:, None])
            exact = beta/np.pi * np.exp(-beta*x/2)/(1+np.exp(-beta*x))
            for d, e in [(1, 0), (0, 5), (2, 6), (9, 15)]:
                y, bound = midpoint(g, beta, d, e)
                self.assertLess(abs(exact-y).max(), bound+1.e-14)

    def test_response_is_positive_and_normalized(self):
        beta = 1/(.08617333262*6)
        x = np.arange(-35.8, 36., .8)
        filt = design(x, beta)
        self.assertGreaterEqual(filt.weights.min(), 0.)
        self.assertAlmostEqual(filt.weights.sum(), 1.)
        self.assertAlmostEqual(filt.coefficients.sum(), 1.)
        self.assertAlmostEqual(filt.coefficients @ filt.omega, 0.)
        self.assertAlmostEqual(float(filt.target(0.)), .13)
        bound = filt.check(step=.004)["bound"]
        self.assertLess(bound, .001)
        rng = np.random.default_rng(27)
        p = rng.uniform(-75, 75, 15)
        weights = rng.dirichlet(np.ones(len(p)))
        green = 1/(1j*filt.omega[:, None]-p) @ weights
        exact = filt.target(p) @ weights
        measured = filt.weights @ instrument(x[:, None]-p, beta, 1., 128) @ weights
        self.assertAlmostEqual(filt.imaginary(green), exact)
        self.assertGreaterEqual(filt.target(p).min(), 0.)
        self.assertLess(abs(exact-measured), bound)


if __name__ == "__main__":
    unittest.main()
