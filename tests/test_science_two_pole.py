import unittest
from dataclasses import replace

import numpy as np

from cascade_science.exact_impurity import solve
from cascade_science.ipt_reference import moment, pair_min
from cascade_science.two_pole import Bath, Problem, compress


class ProjectionTests(unittest.TestCase):
    def test_exact_two_level_recovery(self):
        z = np.array([3j, 4.+12j])
        original = Bath(np.array([-4., 8.]), np.array([10., 22.]))
        fit = compress(z, original.delta(z))
        np.testing.assert_allclose(fit.energy, original.energy, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(fit.weight, original.weight, atol=1.e-12, rtol=0.)
        with self.assertRaises(ValueError):
            compress(z, 8/(z-1))
        with self.assertRaises(ValueError):
            compress(z, -original.delta(z))

    def test_projection_properties(self):
        z = np.array([3j, 60j])
        e, w = np.array([-200., -3., .1, 20., 50.]), np.array([1., 4., 2., 5., 11.])
        d = (1/(z[:, None]-e)) @ w
        b = compress(z, d)
        np.testing.assert_allclose(b.delta(z), d, rtol=1.e-13)
        self.assertGreater(min(b.weight), 0.)
        self.assertLess(sum(b.weight), sum(w))
        self.assertGreater(min(b.energy), min(e))
        self.assertLess(max(b.energy), max(e))
        v, a, c, hop = b.chain()
        np.testing.assert_allclose(v*v/(z-a-hop*hop/(z-c)), d, rtol=1.e-13)

    def test_general_fock_cross_check(self):
        z = np.array([3j, 1.+2j, 47.+.2j])
        for n in (2, 4):
            b = Bath(np.array([-22., 4.]), np.array([90., 7.]))
            q = Problem(n, .9, 57., 26., b)
            gt, direct = q.exact(), q.exact("fock")
            np.testing.assert_allclose(gt.green(z), direct.green(z), atol=2.e-11, rtol=0)
            np.testing.assert_allclose([gt.n, gt.pair, gt.order, gt.log_z],
                                       [direct.n, direct.pair, direct.order, direct.log_z], rtol=2.e-11)
            self.assertGreater(gt.pair, pair_min(gt.n, n))

    def test_decoupled_bath_orbital(self):
        for e1 in (-4., 3.):
            b = Bath(np.array([.5, e1]), np.array([9., 0.]))
            q = Problem(4, .8, 8., 5., b)
            ed = q.exact()
            ref = solve(4, .8, 8., 5., .5, 3.)
            np.testing.assert_allclose([ed.n, ed.pair, ed.order, ed.log_z],
                                       [ref.n, ref.pair, -1.2*ref.mixing,
                                        ref.log_partition+4*np.logaddexp(0., -.8*e1)], atol=1.e-12)
            np.testing.assert_allclose(ed.green(.2j), ref.green(.2j), atol=1.e-12)

    def test_hybridization_order_and_moments(self):
        b = Bath(np.array([-24., 21.]), np.array([100., 144.]))
        q = Problem(4, 1., 58.16, 39., b)
        ed = q.exact()
        eps = 1.e-5
        zp, zm = [replace(q, bath=replace(b, weight=b.weight*np.exp(a))).exact().log_z
                  for a in (eps, -eps)]
        self.assertAlmostEqual((zp-zm)/(2*eps), ed.order, delta=1.e-7)
        first = 3*q.u*(ed.n-.5)-q.mu
        second = first**2 + sum(b.weight) + moment(ed.n, ed.pair, q.u, q.flavors)
        self.assertAlmostEqual(ed.weight @ ed.energy, first, delta=1.e-10)
        self.assertAlmostEqual(ed.weight @ ed.energy**2, second, delta=1.e-8)

    def test_ipt_identity_and_negative_margin(self):
        b = Bath(np.array([-24., 21.]), np.array([100., 144.]))
        for shift in (15., 0.):
            q = Problem(8, 1., 58.16, 94., b, shift)
            step, _ = q.fixed([.7, .3])
            self.assertLess(max(abs(step.residual)), 1.e-10)
            self.assertLess(step.pair-pair_min(step.n), -.002)
            z = np.r_[1j*np.geomspace(.2, 1000., 20), 28.+.5j]
            np.testing.assert_allclose(step.sigma(z), q.direct(z, step.n, step.pair), atol=1.e-9, rtol=1.e-10)
            self.assertLess(step.sigma(z).imag.max(), 0.)


if __name__ == "__main__":
    unittest.main()
