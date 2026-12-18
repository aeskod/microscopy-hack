import unittest

import numpy as np

from cascade_science.exact_impurity import solve
from cascade_science.ipt_reference import discrete_second, interpolate
from cascade_science.two_site import (auxiliary, exchange, exchange_multiplets, first_lines,
                                      finite_ipt, ground_exact, ground_ipt)


class SymmetricImpurity(unittest.TestCase):
    def test_lowest_sector_and_first_poles(self):
        for n in [2, 4, 8]:
            v, u = .018, 1.
            e, x, y = ground_exact(n, u, v)
            r = solve(n, 40/v**2, u, 0., 0., v)
            self.assertAlmostEqual(e, -r.log_partition*v**2/40)
            self.assertAlmostEqual(x, n*(n-1)/2*(r.pair-r.n)+n*n/8)
            self.assertAlmostEqual(x*u+v*y, e)
            low = abs(r.poles) < .25
            (omega, weight), _ = first_lines(n, u, v)
            self.assertAlmostEqual(r.weights[low].sum(), weight)
            self.assertAlmostEqual((r.weights[low] @ abs(r.poles[low]))/weight, omega)

    def test_degeneracy_factors(self):
        for n in [2, 4, 6, 8, 10, 12]:
            t = .0002
            _, x, y = ground_exact(n, 1., t)
            pred = ground_ipt(n, 1., t)
            (e, w), (ei, wi) = first_lines(n, 1., t)
            coeff = n*(n+2)
            scaled = np.array([x, -y*t/2, pred.charge_energy, -pred.mixing*t, e, w, ei, wi])/t**2
            np.testing.assert_allclose(scaled, [coeff, coeff, 8, 8*n, 2*(n+1), 4*(n+1)**2, 6, 36],
                                       rtol=7.e-5)

    def test_two_flavors_exact_and_nonzero_curl(self):
        for n in (2, 4, 8):
            for v in (.05, .5, 2.):
                u = 1.
                a = ground_ipt(n, u, v)
                if n == 2:
                    _, x, y = ground_exact(n, u, v)
                    self.assertAlmostEqual(a.charge_energy, x)
                    self.assertAlmostEqual(a.mixing, y)
                    self.assertEqual(a.curl, 0.)
                else:
                    self.assertLess(a.curl, 0.)
                h = 1.e-5
                dx = ground_ipt(n, u, v+h).charge_energy-ground_ipt(n, u, v-h).charge_energy
                dy = ground_ipt(n, u+h, v).mixing-ground_ipt(n, u-h, v).mixing
                self.assertAlmostEqual((dx-dy)/(2*h), a.curl, delta=2.e-7)

    def test_thermal_matrix_matches_interpolation(self):
        for n in (2, 8):
            beta, u, v = .25, 58.16, 2.
            z = np.array([-7+.1j, 1j, 35+3j])
            a = finite_ipt(n, beta, u, v)
            h = auxiliary(n, beta, u, v)
            mat = np.linalg.inv(z[:, None, None]*np.eye(len(h))-h)
            s2 = discrete_second(z, beta, u, [-v, v], [.5, .5], n)
            sig = interpolate(z, s2, beta, u, 0., 0., .5, a.pair, .5, n)
            np.testing.assert_allclose(a.mass*mat[:, 0, 0], sig, rtol=5.e-12)
            limit = finite_ipt(n, 300., u, v)
            ground = ground_ipt(n, u, v)
            self.assertAlmostEqual(limit.charge_energy, ground.charge_energy)
            self.assertAlmostEqual(limit.mixing, ground.mixing)

    def test_domain(self):
        with self.assertRaises(ValueError):
            ground_ipt(7, 5., 1.)
        with self.assertRaises(ValueError):
            first_lines(8, 5., 0.)

    def test_exchange_manifold(self):
        for n in (2, 4, 6, 8):
            self.assertEqual(exchange_multiplets(n)[n*(n+2)], 1)
            self.assertEqual(exchange(n, 0.)[0], (n, -2*n))
            self.assertEqual(exchange(n, 100.)[0], (n*(n+2), -2*n*(n+2)))
            for xi in (.01, .1, .5):
                t = .0001
                (x, y), (a, b) = exchange(n, xi)
                ed = solve(n, xi/t**2, 1., 0., 0., t)
                ipt = finite_ipt(n, xi/t**2, 1., t)
                np.testing.assert_allclose(
                    [ed.charge_energy/t**2, ed.mixing/t, ipt.charge_energy/t**2, ipt.mixing/t],
                    [x, y, a, b], rtol=1.e-5)

    def test_thermal_trace_derivative(self):
        for n in (2, 4, 8):
            v, u, mu, e, b = 2., 6.3, 1.5, -.2, 1.7
            sol = solve(n, b, u, mu, e, v)
            h = .0001
            f = [solve(n, b, u, mu, e, w).log_partition for w in (v-h, v+h)]
            self.assertAlmostEqual(sol.mixing, (f[0]-f[1])/(2*h*b), delta=1.e-7)
            self.assertAlmostEqual(sol.charge_energy, n*(n-1)/2*(sol.pair-sol.n)+n*n/8)
