import unittest
from math import comb

import numpy as np

from cascade_science import exact_impurity, exchange_bath, exchange_spectrum, three_site, two_site
from cascade_science.ipt_reference import discrete_second, interpolate


class ThreeSiteTests(unittest.TestCase):
    def test_multiplicities(self):
        for flavors in (1, 3, 7):
            sectors = list(three_site.spectators(flavors, "gt"))
            for charge in range(flavors+1):
                actual = sum(g*np.sum(h.count == charge) for g, h in sectors)
                self.assertEqual(actual, comb(flavors, charge)*4**flavors)

    def test_direct_fermions(self):
        zz = np.array([.1j, .2+.3j, 3+.1j])
        for n in (2, 4):
            for t in (None, .02, .15):
                args = (n, .12, 4.7, t)
                a, b = [three_site.solve(*args, rep) for rep in ("gt", "fock")]
                self.assertEqual(a.dimension, b.dimension)
                np.testing.assert_allclose([a.x, a.y, a.log_z], [b.x, b.y, b.log_z], atol=1.e-11)
                np.testing.assert_allclose(a.green(zz), b.green(zz), rtol=0., atol=2.e-10)

    def test_zero_width(self):
        for n in (2, 4, 8):
            xi, t = .1, .015
            scale = xi/t**2
            ed = exact_impurity.solve(n, scale, 1., 0., 0., t)
            a = three_site.solve(n, xi, 0., t)
            np.testing.assert_allclose([a.x, a.y, a.log_z],
                                       [ed.charge_energy, ed.mixing, ed.log_partition+n*np.log(2)],
                                       rtol=0., atol=1.e-10)
            z = np.array([.03j, .2+.1j, 1j])
            np.testing.assert_allclose(a.green(z), ed.green(z), rtol=0., atol=1.e-10)
            effective = three_site.solve(n, xi, 0.)
            s = exchange_spectrum.coefficients(n, xi)
            np.testing.assert_allclose(effective.green(z), s.inner(z), atol=1.e-10)
            c = exchange_bath.predict(effective, t)
            d = exchange_spectrum.predict(n, xi, t)
            np.testing.assert_allclose([c.x, c.y, c.mass], [d.x, d.y, d.mass], rtol=0., atol=1.e-11)
            np.testing.assert_allclose(c.green(z), d.green(z), atol=1.e-11)
            p = exchange_bath.ipt(n, xi, 0., t)
            q = two_site.finite_ipt(n, scale, 1., t)
            np.testing.assert_allclose([p.x, p.y, p.mass], [q.charge_energy, q.mixing, q.mass], atol=1.e-10)

    def test_exact_exchange_moments(self):
        z = np.array([3j, .1+.4j, -3.+1j, 50j, 5000j])
        for n in (2, 4, 8):
            for width in (1., 8., 24.):
                q = three_site.solve(n, .1, width)
                m = exchange_bath.memory(q, 24)
                rem = exchange_bath.remainder(q, z)
                np.testing.assert_allclose(m.exact(z), rem, rtol=1.e-8, atol=1.e-10)
                self.assertTrue(np.all(rem.imag <= 0))
                self.assertTrue(np.all(m.residues >= 0))
                self.assertAlmostEqual(m.w, 4*(1+q.x), delta=1.e-10)
                self.assertAlmostEqual(m.residues.sum(), (q.weights @ q.poles**2)/m.w**2-1, delta=1.e-10)
                self.assertGreater(q.x, n)

    def test_direct_ipt(self):
        z = np.array([.0001j, .002+.001j, .02+.4j, 3j])
        for width, xi, t in [(2., .02, .1), (8., .1, .005), (0., .1, .05)]:
            n = 8
            b, d = xi/t**2, width*t**2
            s = exchange_bath.ipt(n, xi, width, t)
            e, v = np.linalg.eigh([[0., t, 0.], [t, 0., d], [0., d, 0.]])
            pair = (2*s.x-n/2+n*n/4)/(n*(n-1))
            sos = discrete_second(z, b, 1., e, v[0]**2)
            dyn = interpolate(z, sos, b, 1., 0., 0., .5, pair, .5)
            expected = 1/(z-t*t*z/(z*z-d*d)-dyn)
            np.testing.assert_allclose(expected, s.green(z), rtol=2.e-9, atol=1.e-10)

    def test_dyadic_nodes(self):
        for order in (3, 8, 16):
            nodes, weights = exchange_bath.discrete_nodes(order, 11)
            true = np.arange(2048)/2048
            for j in range(2*order):
                self.assertAlmostEqual(weights @ (nodes/2048)**j, (true**j).sum(), delta=2.e-10)

    def test_finite_width_orders(self):
        xi, width, n = .1, 8., 4
        z = np.array([.2j, 1j, 2j, 6j])
        s = three_site.solve(n, xi, width)
        loss = []
        for t in (.0025, .00125):
            ed = three_site.solve(n, xi, width, t)
            corr = exchange_bath.predict(s, t)
            oracle = exchange_bath.predict(s, t, 24, 84)
            np.testing.assert_allclose([corr.x, corr.y], [oracle.x, oracle.y], rtol=0, atol=1.e-12)
            self.assertLess(corr.cutoff_bound, 1.e-15)
            loss.append([max(abs(ed.green(x)-corr.green(x))) for x in (z*t*t, z)])
        np.testing.assert_allclose(np.divide(*loss), [4., 16.], rtol=.03)

    def test_bounded_inputs(self):
        for n, xi, width, t in [(2, .1, -1., .2), (3, .1, 1., .1), (4, 0., 4., .01), (8, .1, 1., 0.)]:
            with self.assertRaises(ValueError):
                three_site.solve(n, xi, width, t)
        with self.assertRaises(ValueError):
            three_site.solve(8, .1, 1., None, "fock")
        with self.assertRaises(ValueError):
            exchange_bath.predict(three_site.solve(2, .1, 1., .1), .01)


if __name__ == "__main__":
    unittest.main()
