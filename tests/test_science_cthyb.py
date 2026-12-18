from unittest import TestCase
from unittest.mock import patch

import numpy as np

from cascade_science.ctdmft import project
from cascade_science.cthyb import _length, _log_weight, _propose, discrete_bath, simulate
from cascade_science.exact_impurity import solve
from cascade_science.impurity_projection import constrained
from cascade_science.ipt_reference import Matsubara


class SegmentRules(TestCase):
    def test_proposal_reversibility(self):
        for full in (0, 1):
            for times, start, frac in [
                    ([], .2, .6), ([], .9, .3), ([.25, .5], .3, .1),
                    ([.25, .5], .88, .8), ([.2, .4, .6, .7], .05, .5),
                    ([.2, .4, .6, .7], .5, .25)]:
                with self.subTest(occ=full, times=times, start=start):
                    count = len(times)
                    arr, trial, dest = (np.zeros(16) for _ in range(3))
                    arr[:count] = times
                    with patch("numpy.random.random", side_effect=[start, frac]):
                        k, new, a, dx, sign, lr = _propose.py_func(arr, count, full, 0, 1.7, trial)
                    self.assertEqual(k, count+2)
                    self.assertTrue(np.all(np.diff(trial[:k]) > 0))
                    self.assertAlmostEqual(_length(trial, k, new, 0., 1.)-_length(arr, count, full, 0., 1.),
                                           dx*sign)
                    i = int(np.flatnonzero(trial[:k] == a)[0])
                    with patch("numpy.random.randint", return_value=i):
                        n, before, b, dy, reverse, rl = _propose.py_func(trial, k, new, 1, 1.7, dest)
                    self.assertEqual((n, before, reverse), (count, full, -sign))
                    self.assertAlmostEqual(dy, dx)
                    self.assertAlmostEqual(a, b)
                    self.assertAlmostEqual(lr+rl, 0.)
                    np.testing.assert_array_equal(arr[:n], dest[:n])

    def test_wrapping_and_shift_at_single_order(self):
        bath = discrete_bath(1., [.8], [3.], intervals=2000)
        work = np.empty((4, 4))
        arr, dest = np.array([.11, .49]), np.zeros(8)
        for full in (0, 1):
            occupied = _length(arr, 2, full, 0., 1.)
            expected = np.log(9.) - np.logaddexp(0., -.8) - .8*(1-occupied)
            self.assertAlmostEqual(_log_weight(arr, 1, full, bath, work), expected)
            for i, shift in [(0, .01), (1, .99), (0, .75), (1, .4)]:
                with patch("numpy.random.randint", return_value=i), patch("numpy.random.random", return_value=shift):
                    n, now, _, width, sign, lr = _propose.py_func(arr, 2, full, 2, 1., dest)
                self.assertEqual(lr, 0.)
                self.assertAlmostEqual(_length(dest, n, now, 0., 1.)-occupied, width*sign)

    def test_single_pole_projection(self):
        z = 1j*np.pi*(2*np.arange(128)+1)
        delta = 15/(z+4)
        s = 274/(z-7.)
        green = 1/(z+8.-s-delta)
        np.testing.assert_array_equal(project(z, 8., 0., delta, green), 0.)
        np.testing.assert_allclose(project(z, 8., 274., delta, green), s, atol=1.e-6)
        with self.assertRaises(ValueError):
            project(z, 8., -1., delta, green)

    def test_fixed_seeds_against_lehmann(self):
        for nf, u, mu, e, v in [(2, 0., 1.1, 1.4, 1.8), (8, 58.16, 78., 0., 2.)]:
            with self.subTest(nf=nf):
                ref = solve(nf, 1., u, mu, e, v)
                bath = discrete_bath(1., [e], [v])
                opts = dict(flavors=nf, seed=94612, chains=6, warm=700, blocks=8,
                            draws=350, skip=32, frequencies=2)
                r = simulate(1., u, mu, bath, workers=2, **opts)
                expectation = r.samples.mean(axis=(0, 1))
                np.testing.assert_allclose(expectation[:2], [ref.n, ref.pair], atol=.014)
                np.testing.assert_allclose(r.green.mean(axis=(0, 1)),
                                           ref.green(1j*np.pi*np.array([1, 3])), atol=.012)
                h = 1.e-5
                def log_z(scale):
                    return solve(nf, 1., u, mu, e, v*scale).log_partition
                self.assertAlmostEqual(expectation[2], (log_z(1+h)-log_z(1-h))/(4*h), delta=.14)
                self.assertTrue((r.acceptance >= 0).all() and (r.acceptance <= 1).all())
                if nf == 2:
                    repeat = simulate(1., u, mu, bath, workers=1, **opts)
                    np.testing.assert_array_equal(r.samples, repeat.samples)

    def test_empty_bath_estimator_is_undefined(self):
        with self.assertRaises(ValueError):
            simulate(1., 1., 0., np.zeros(100), frequencies=1)

    def test_constrained_projection_against_exact_bath(self):
        ref = solve(8, 1., 58.16, 78., 0., 2.)
        grid = Matsubara(1., 512)
        delta = 4/grid.z
        obs = ref.green(grid.z[:32])
        fit = constrained(grid, 78., 58.16, delta, obs, ref.n, ref.pair)
        self.assertTrue(fit.accepted)
        self.assertTrue(np.all(fit.sigma.imag < 0))
        self.assertLess(abs(grid.occ(fit.green)-ref.n), 5.e-5)
        self.assertLess(abs(grid.trace(fit.sigma*fit.green)/(7*58.16)+ref.n**2-ref.pair), 5.e-5)
        self.assertLess(fit.rms, 1.e-4)
        with self.assertRaises(ValueError):
            constrained(grid, 78., 58.16, delta, obs, ref.n, 0.)
