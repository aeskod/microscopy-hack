import unittest
from dataclasses import replace

import numpy as np
from scipy.special import expit

from cascade_science.atomic_mirror import AtomicMirror
from cascade_science.exact_impurity import solve
from cascade_science.ipt_reference import interpolate, moment, two_level
from cascade_science.pole_response import one_sided


def derivative(fun, step):
    samples = [fun(w) for w in np.r_[0., step/np.array([8, 4, 2, 1])]]
    return one_sided(samples, step)[0]


class MirrorTests(unittest.TestCase):
    def test_diagonalization_and_full_convolution(self):
        for q in (AtomicMirror(2, 2., 0., .25), AtomicMirror(3, 2., 0., 0.),
                  AtomicMirror(4, 1., -.375, -.125), AtomicMirror(8, 2., 1.375, .375)):
            z = np.array([1j*np.pi/q.beta, -.2+.9j])

            def sample(w):
                a = solve(q.flavors, q.beta, 1., q.mu, q.bath, np.sqrt(w))
                m, s = two_level(z, q.beta, 1., q.bath, np.sqrt(w), a.n, q.flavors)
                sigma = interpolate(z, s, q.beta, 1., q.mu, m, a.n, a.pair, a.n, q.flavors)
                ipt = 1/(z+q.mu-(q.flavors-1)*(a.n-.5)-w/(z-q.bath)-sigma)
                return np.r_[a.log_partition, a.n, a.pair, moment(a.n, a.pair, 1., q.flavors),
                             a.green(z), ipt]

            actual, approx = q.response(z)
            np.testing.assert_allclose(derivative(sample, 5.e-5), np.r_[q.statics, actual, approx],
                                       atol=1.e-7, rtol=0.)

    def test_isolated_mirrors_from_raw_transitions(self):
        for n in (2, 3, 4, 8):
            q = AtomicMirror(n, .5, .375, .375)

            def masses(w):
                a = solve(n, q.beta, 1., q.mu, q.bath, np.sqrt(w))
                return (abs(q.mirrors[:, None]-a.poles) < .1)@a.weights

            ref = [q.mirror_weight(k) for k in range(n-1)]
            self.assertGreater(min(ref), 0.)
            np.testing.assert_allclose(derivative(masses, 2.e-6), ref, atol=2.e-9, rtol=0.)

    def test_symmetric_two_flavors(self):
        z = np.array([.2j, -.3+.5j, 2j])
        for beta in (.125, 2., 8.):
            q = AtomicMirror(2, beta, 0., .25)
            self.assertAlmostEqual(q.mirror_weight(0)/q.ipt_mirror_weight(), 2*expit(-beta/2), 12)
            q = replace(q, bath=0.)
            expected = (z*z+.75)/(z*(z*z-.25)**2)
            for val in q.response(z):
                np.testing.assert_allclose(val, expected, atol=1.e-12, rtol=0.)
            np.testing.assert_allclose(q.direct_pole()[1:3], [12., 12.], atol=1.e-12)

    def test_missing_mirrors_at_grid_and_midpoints(self):
        for n in (6, 7, 8):
            q = AtomicMirror(n, 2., 0., 0.)
            for r in np.r_[q.levels, q.levels+.5, q.levels+.25]:
                model = replace(q, bath=r)
                candidates = np.r_[model.levels, r, 2*model.aux-r]
                missing = [k for k, x in enumerate(model.mirrors) if x not in candidates]
                self.assertGreaterEqual(len(missing), n-1-(n-1)//2-2)
                self.assertTrue(all(model.mirror_weight(k) > 0 for k in missing))

    def test_resonant_and_nearly_resonant_channels(self):
        q = AtomicMirror(3, 2., .375, 0.)
        z = np.array([.4j, .5+.1j])
        for energy in (*q.levels, q.aux):
            ref = replace(q, bath=energy)
            for delta in (-1.e-12, 1.e-12):
                moved = replace(q, bath=energy+delta)
                np.testing.assert_allclose(moved.response(z), ref.response(z), atol=1.e-8, rtol=0.)
            self.assertGreater(abs(np.diff(ref.response(z), axis=0)).max(), 1.e-3)
        order, true, ipt, _ = AtomicMirror(3, 2., 0., 0.).direct_pole()
        self.assertEqual(order, 3)
        self.assertGreater(true, ipt)

    def test_gap_and_laurent_coefficients(self):
        for n in (2, 3, 4, 8):
            q = AtomicMirror(n, 2., .375, .25)
            k = np.arange(n)
            f = expit(-q.beta*q.levels)
            up, down = (n-1-k)*f, k*(1-f)
            np.testing.assert_allclose(q.weights[:-1]*up[:-1], q.weights[1:]*down[1:])
            link = np.diag(np.sqrt(up[:-1]*down[1:]), 1)
            gap = np.linalg.eigvalsh(np.diag(up+down)-link-link.T)[1]
            self.assertGreaterEqual(gap+1.e-13, 1-(n-1)*max(np.diff(f)))
            for r in (*q.levels, q.levels[0]+.5, q.bath):
                model = replace(q, bath=r)
                order, exact, ipt, bound = model.direct_pole()
                self.assertGreater(bound, 0.)
                self.assertGreaterEqual(exact-ipt+1.e-11, bound)
                poles = np.r_[model.levels, model.mirrors, 2*q.aux-r]
                radius = .25*min(abs(poles[poles != r]-r))
                dz = radius*np.exp(1j*(2*np.arange(32)+1)*np.pi/64)
                coeff = np.mean((np.array(model.response(r+dz))*dz**order).real, axis=1)
                np.testing.assert_allclose(coeff, [exact, ipt], atol=1.e-10, rtol=0.)

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            AtomicMirror(1, 1., .5, 0.)
        with self.assertRaises(ValueError):
            AtomicMirror(4, 0., .5, 0.)
        q = AtomicMirror(2, 1., 0., .5)
        with self.assertRaises(ValueError):
            q.mirror_weight(0)
        with self.assertRaises(ValueError):
            q.ipt_mirror_weight()
        with self.assertRaises(ValueError):
            q.response(0.)


if __name__ == "__main__":
    unittest.main()
