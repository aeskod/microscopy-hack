import unittest

import numpy as np

from cascade_science.exact_impurity import solve
from cascade_science.satellite import exact, prediction
from cascade_science.two_site import first_lines, ground_ipt


class SatelliteExpansion(unittest.TestCase):
    def test_exact_multiplets(self):
        for n in (2, 4, 8):
            t = .015
            ref = solve(n, 40/t**2, 1., 0., 0., t)
            r = exact(n, t)
            z = np.array([.1j, .02+.1j, .2+1j, 2.+.04j])
            np.testing.assert_allclose(r.green(z), ref.green(z), atol=1.e-10, rtol=0)
            np.testing.assert_allclose([r.e[0], r.w[0]], first_lines(n, 1., t)[0], atol=1.e-12)

    def test_original_closure(self):
        for n in (2, 4, 8, 12):
            for t in (.003, .05, .2):
                s = prediction(n, t, "stock")
                a = ground_ipt(n, 1., t)
                np.testing.assert_allclose([s.x, s.y, s.c], [a.charge_energy, a.mixing, a.mass],
                                           atol=5.e-13, rtol=0)

    def test_spectral_balance(self):
        for n in (2, 4, 8, 12):
            for t in (.004, .01, .025):
                for s in [exact(n, t), *(prediction(n, t, k) for k in ("satellite", "stock", "shift"))]:
                    self.assertLess(max(map(abs, s.balance(n, t).values())), 1.e-9)
                    self.assertGreaterEqual(min(s.w), 0)
                    self.assertLess(s.green(.4+.08j).imag, 0.)

    def test_satellite_is_required_for_first_moments(self):
        # Even powers in the normalized series. Extrapolate the t -> 0
        # coefficient rather than comparing to a finite-t value as if exact.
        def coefficients(fn, n, t):
            s = fn(n, t)
            return np.array([s.x/t**2, s.y/t, s.e[0]/t**2, s.w[0]/t**2,
                             s.w[abs(s.e-2) < .5].sum()/t**2])

        def extrapolate(fn, n):
            c, f = [coefficients(fn, n, t) for t in (.0005, .00025)]
            return (4*f-c)/3

        for n in (4, 6, 8, 10):
            shift = extrapolate(lambda k, t: prediction(k, t, "shift"), n)
            self.assertAlmostEqual(shift[0], .5*(n+2)**2, delta=2.e-5)
            expected = [n*(n+2), -2*n*(n+2), 2*(n+1), 4*(n+1)**2, 4*(n*n-4)/9]
            for fn in (exact, prediction):
                np.testing.assert_allclose(extrapolate(fn, n), expected, rtol=4.e-7, atol=1.e-6)

    def test_matching_order_and_failure_outside_limit(self):
        z = np.geomspace(.15, 4, 45)*1j
        def distance(t):
            return max(abs(exact(8, t).green(z)-prediction(8, t).green(z)))
        self.assertGreater(distance(.005)/distance(.0025), 14.)
        self.assertLess(distance(.005)/distance(.0025), 18.)
        with self.assertRaises(ValueError):
            prediction(8, .25)
        for args in ((2, 0.), (3, .1), (8, np.inf), (2.2, .1)):
            with self.assertRaises(ValueError):
                exact(*args)


if __name__ == "__main__":
    unittest.main()
