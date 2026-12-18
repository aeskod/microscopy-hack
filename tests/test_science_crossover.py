import unittest

import numpy as np

from cascade_science.exact_impurity import solve
from cascade_science.exchange_spectrum import coefficients, predict
from cascade_science.satellite import prediction
from cascade_science.two_site import exchange


class ExchangeTests(unittest.TestCase):
    def test_bath_sum_rules(self):
        for n in (2, 4, 6, 8, 10, 14, 20):
            for xi in (0., .01, .05, .2, 1., 20.):
                s = coefficients(n, xi)
                self.assertAlmostEqual(s.rho.sum(), 1., places=12)
                self.assertAlmostEqual(s.k, exchange(n, xi)[0][0], places=10)
                self.assertAlmostEqual(s.w.sum(), 4*(1+s.k), places=9)
                self.assertAlmostEqual((s.rho*s.c/2) @ np.tanh(xi*s.c/2), s.k/n-1, places=11)
                self.assertTrue(np.all(s.rho > 0))
                if xi < .5:
                    np.testing.assert_array_equal(s.c, np.arange(2, 2*n+3, 4))

    def test_schur_inverse(self):
        z = np.array([.01j, .2+1j, -4+.4j, 9+3j, 22+.2j])
        for n in (2, 4, 8, 12):
            for xi in (.001, .1, .2, 10., 1000.):
                s = coefficients(n, xi)
                self.assertTrue(np.all(s.b >= 0))
                self.assertAlmostEqual(s.b.sum(), (s.w @ s.c**2)/s.w.sum()**2-1, places=12)
                direct = -1/z-1/s.inner(z)
                rational = -z/s.w.sum()+(z[:, None]/(z[:, None]**2-s.d**2)) @ s.b
                np.testing.assert_allclose(direct, rational, rtol=1.e-11, atol=1.e-12)

    def test_jensen_gap(self):
        for n in (2, 4, 6, 8, 12):
            for xi in (.01, .05, .1, .2):
                s = coefficients(n, xi)
                a = np.sqrt(1+s.k)
                self.assertGreater(a*np.tanh(a*xi), s.k/n-1)

    def test_lehmann(self):
        for n in (2, 4, 6, 8):
            for xi in (.02, .1, .2, .5):
                t = .0002
                r = t*t
                s = coefficients(n, xi)
                ed = solve(n, xi/r, 1., 0., 0., t)
                low = abs(ed.poles) < .2
                ids = np.argmin(abs(abs(ed.poles[low, None])/r-s.c), axis=1)
                observed = np.bincount(ids, ed.weights[low]/r, minlength=len(s.c))
                np.testing.assert_allclose(observed, s.w, rtol=4.e-4, atol=1.e-6)
                high = abs(abs(ed.poles)-2) < .5
                np.testing.assert_allclose(ed.weights[high].sum()/r, s.h, rtol=1.e-4, atol=1.e-6)

    def test_thermal_moments_and_dyson(self):
        z = np.array([.0001j, -.1+.02j, 1j, 2+.1j])
        for n in (2, 4, 8, 10):
            for method in ("cold", "compressed", "resolved"):
                for t in (.001, .025):
                    s = predict(n, .1, t, method)
                    self.assertLess(max(map(abs, s.balance().values())), 1.e-9)
                    self.assertTrue(np.all(s.residues > 0))
                    self.assertTrue(np.all(s.green(z).imag < 0))
                    np.testing.assert_allclose(s.green(z), 1/(z-t*t/z-s.sigma(z)), atol=2.e-10)

    def test_two_scales(self):
        z = np.geomspace(.15, 4, 35)*1j
        errors = []
        for t in (.0025, .00125):
            r = t*t
            ed = solve(8, .1/r, 1., 0., 0., t)
            s = predict(8, .1, t)
            errors.append([max(abs(s.green(w)-ed.green(w))) for w in (z, z*r*5)])
        outer, inner = np.divide(*errors)
        self.assertLess(abs(outer-16), .5)
        self.assertLess(abs(inner-4), .1)

    def test_cold_limit(self):
        for n in (2, 4, 8):
            t = .01
            old, new = prediction(n, t), predict(n, 1000., t)
            z = np.array([.1j, t*t*(1+2j), 1j])
            np.testing.assert_allclose(old.green(z), new.green(z), atol=1.e-10, rtol=1.e-11)

    def test_guards(self):
        for n, xi, t in ((2, 0., .01), (3, .1, .02), (2, np.inf, .1), (8, .5, .2),
                         (8, .04, .0), (2, .1, np.nan)):
            with self.assertRaises(ValueError):
                predict(n, xi, t)


if __name__ == "__main__":
    unittest.main()
