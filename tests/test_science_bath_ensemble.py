import unittest

import numpy as np

from cascade_science.bath_ensemble import Bath, binomial, combine, exact, one_level_quadrature, oracle_ipt
from cascade_science.ipt_reference import moment


class EnsembleTests(unittest.TestCase):
    def setUp(self):
        self.target = Bath(3, 2., .64, (-.32, .65), (.21, .41))
        self.z = np.array([-.6+.02j, .1+.05j, .2j, .8+1j, 2j])

    def test_shared_bath_and_moment(self):
        q = self.target
        z = self.z
        est = one_level_quadrature(q, z)
        avg = binomial(q, z, 1)
        np.testing.assert_allclose(est.sigma, avg.sigma, atol=1.e-13)
        np.testing.assert_allclose(est.embedded, 1/(z+q.mu-q.delta(z)-est.sigma), atol=1.e-13)
        self.assertLess(max(est.sigma.imag), 0.)
        self.assertGreater(est.loss, 1.e-6)
        base = moment(est.n, est.pair, 1., 3)
        high = one_level_quadrature(q, np.array([1.e4j]))
        self.assertAlmostEqual(-high.sigma[0].imag*1.e4, base, 6)
        self.assertAlmostEqual(-high.mean_sigma[0].imag*1.e4, base-est.loss, 6)

    def test_binomial_by_enumeration(self):
        q = self.target
        z = self.z
        p = q.weights[0]/sum(q.weights)
        options = [exact(q.two(t), z) for t in [1., .5, .5, 0.]]
        ref = combine(q, z, [p*p, p*(1-p), p*(1-p), (1-p)**2], options)
        cache = {}
        avg = binomial(q, z, 2, cache)
        np.testing.assert_allclose(avg.sigma, ref.sigma, atol=1.e-12)
        self.assertAlmostEqual(avg.pair, ref.pair, 12)
        nxt = binomial(q, z, 4, cache)
        self.assertEqual(len(cache), 5)
        np.testing.assert_allclose(nxt.sigma, binomial(q, z, 4).sigma, atol=1.e-13)
        other = binomial(q, z+1j, 2, cache)
        self.assertEqual(len(cache), 8)
        self.assertTrue(np.isfinite(other.embedded).all())

    def test_vanishing_added_mass(self):
        q = self.target
        z = np.array([1j])
        delta, interp = [], []
        for v in [.01, .005, .0025]:
            b = q.group(q.levels, [w*v for w in q.weights])
            ref = exact(b, z)
            est = one_level_quadrature(b, z)
            model = oracle_ipt(b, z, ref.n, ref.pair)
            delta.append(abs(est.sigma[0]-ref.sigma[0]))
            interp.append(abs(model[0]-ref.sigma[0]))
        for i in (1, 2):
            self.assertTrue(.23 < delta[i]/delta[i-1] < .27)
            self.assertTrue(.47 < interp[i]/interp[i-1] < .53)

    def test_single_pole_and_validation(self):
        q = self.target.two(1.)
        z = self.z
        ref = exact(q, z)
        for k in [1, 2, 32]:
            a = binomial(q, z, k)
            np.testing.assert_allclose(a.sigma, ref.sigma, atol=1.e-13)
            self.assertEqual(a.variance, 0.)
        repeated = q.group([.65, .65], [.3, .32])
        np.testing.assert_allclose(one_level_quadrature(repeated, z).embedded,
                                   exact(repeated, z).g, atol=1.e-11)
        with self.assertRaises(ValueError):
            exact(q, -z)
        with self.assertRaises(ValueError):
            combine(q, z, [1., .3], [ref, ref])
        with self.assertRaises(ValueError):
            q.group([.65, 0.], [-.2, .3])


if __name__ == "__main__":
    unittest.main()
