from fractions import Fraction as Q
from math import cos, cosh, pi, sin
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit

from cascade_science.thermal_bridge import Box, Samples, bridge_bound, cdf, suggest, verify, violation


def synthetic(t, q, energies, weights, field=0., zero=0., stretch=0., origin=0., slope=0.):
    w = np.array(weights, float)
    e = np.array(energies)
    def at(x):
        y = (1+stretch)*x+origin
        z = brentq(lambda m: w@expit((m-e)/t)-sum(w)/2-y, min(e)-100*t, max(e)+100*t)
        return z-field*y-zero-slope*x
    return Samples(Q(t), tuple(map(Q, q)), tuple(Q(at(x)) for x in q))


class TestBridge(unittest.TestCase):
    def test_kernel(self):
        for a in (.13, .28, .30, .5, .73, .96):
            def density(z):
                return sin(pi*a)/(2*pi*a*(cosh(z)+cos(pi*a)))
            self.assertAlmostEqual(quad(density, -70., 70., epsabs=1.e-12, epsrel=1.e-12)[0], 1., 11)
            for x in (-7., -.21, 0., .35, 1.8, 13.):
                v = quad(lambda z: density(z)*expit((x-z)/a), -70., 70.,
                         epsabs=1.e-12, epsrel=1.e-12)[0]
                self.assertAlmostEqual(v, expit(x), 10)
                self.assertAlmostEqual(quad(density, -70., x, epsrel=1.e-12,
                                            epsabs=1.e-12)[0], cdf(x, a), 10)

    def test_interval(self):
        for a in (Q(1, 11), Q(7, 25), Q(3, 10), Q(1, 2)):
            for x in map(Q, ("0", "-0.1", "0.125", "1", "-1.911", "11", "27.5203", "28", "-180")):
                low, high = bridge_bound(x, a).fractions()
                val = float(cdf(float(x), a))
                self.assertLessEqual(float(low)-2.e-15, val)
                self.assertGreaterEqual(float(high)+2.e-15, val)
                self.assertLess(high-low, Q(".000008"))

    def test_mixture(self):
        q = np.linspace(-3.1, 3.4, 15)
        e, w = [-124., -50., 22., 33., 167.], [1, 2, 1, 3, 1]
        cold = synthetic(1., q, e, w, 21., -2.)
        for mass in (None, 8):
            for stretch, origin, slope in ((0., 0., 0.), (.03, -.04, -.25), (-.03, .04, .25)):
                b = Box(Q(20), Q(22), Q("1e-6"), mass, Q(".031"), Q(".041"),
                        Q("-.251"), Q(".251"))
                hot = synthetic(3.7, q, e, w, 21., 9., stretch, origin, slope)
                self.assertIsNone(suggest(cold, hot, b))
                d = Q(11.+21*origin)
                for c, h, f in ((cold, hot, d), (cold.flip(), hot.flip(), -d)):
                    for j in range(len(q)):
                        v = violation(c, h, b, j, f)
                        self.assertTrue(v is None or v <= 0)

    def test_exclusion_even_with_free_zero(self):
        q = np.linspace(-3.8, 3.8, 101)
        cold = synthetic(1., q, [-50., 50.], [4, 4])
        hot = synthetic(3., q, [5.], [8], zero=11.)
        for mass in (None, 8, 24):
            b = Box(Q(0), Q(1), Q(2), mass)
            proof = suggest(cold, hot, b)
            self.assertIsNotNone(proof)
            self.assertGreater(min(verify(cold, hot, b, proof)), 0)
            with self.assertRaises(ArithmeticError):
                verify(cold, hot, b, dict(proof, shift="200"))

    def test_invalid_domains(self):
        with self.assertRaises(ValueError):
            bridge_bound(Q(0), Q(3, 4))
        with self.assertRaises(ValueError):
            Box(Q(2), Q(1), Q(0))
        with self.assertRaises(ValueError):
            Samples(Q(1), (Q(1), Q(1)), (Q(0), Q(1)))

    def test_mass_is_centered(self):
        # Two states at E=0, target X=nu+1.5, NOT nu+1. The input is consistent
        # at unknown offset but cannot be treated as a centered two-state band.
        cold = Samples(Q(1, 2), (Q(-1, 2), Q(0)), (Q(0), Q(1, 2)))
        hot = Samples(Q(1), (Q(-999, 1000), Q(0)), (Q(-1), Q(1)))
        for curve in (cold, hot):
            x = np.array(curve.x, float)+1.5
            self.assertLess(max(abs(float(curve.t)*np.log(x/(2-x))-np.array(curve.u, float))), .125)
        self.assertIsNone(suggest(cold, hot, Box(Q(0), Q(0), Q(1, 8))))
        centered = Box(Q(0), Q(0), Q(1, 8), 2)
        self.assertGreater(min(verify(cold, hot, centered, dict(shift="-3", up=0, down=0))), 0)
