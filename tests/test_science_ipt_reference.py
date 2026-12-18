"""Independent identities for the imaginary-axis and finite-bath benchmarks."""
from dataclasses import replace
import unittest

import numpy as np
from scipy.special import expit

from cascade_science.bath import time_bath
from cascade_science.cthyb import discrete_bath
from cascade_science.exact_impurity import solve
from cascade_science.ipt_reference import (Matsubara, atom, atomic_inverse, discrete_second,
                                           interpolate, moment, pair_min, two_level)
from cascade_science.thf_reference import Lattice, Model, Problem, hamiltonian, mesh


class ImpurityLimits(unittest.TestCase):
    def test_atomic_continuation(self):
        z = np.array([-12+.15j, 3j, 100j])
        for beta, mu in ((1., 0.), (1., 78.), (.1, -45.), (.3, 198.)):
            r = solve(8, beta, 58.16, mu, 2., 0.)
            mt, kernel = two_level(z, beta, r.u, 2., 0., r.n)
            approx = interpolate(z, kernel, beta, r.u, mu, mt, r.n, r.pair, r.n)
            np.testing.assert_allclose(approx, r.sigma(z), atol=3e-8, rtol=1e-9)
            e, lw = atom(beta, r.u, mu)
            np.testing.assert_allclose(np.sum(np.exp(lw)/(z[:, None]-e), axis=1), r.green(z),
                                       atol=2e-12)

    def test_saturation_both_directions(self):
        z = np.array([-.8+.15j, 14j, 101j])
        for sign in [-1, 1]:
            # Asymptote of the ratio when occupation of the minority is tiny.
            mu, u = sign*500., 58.16
            exact = z + mu - sign*2.5*u
            np.testing.assert_allclose(atomic_inverse(z, 1., u, mu), exact, atol=1e-9)

    def test_finite_bath_exact_inputs_do_not_make_ipt_exact(self):
        r = solve(8, 1., 58.16, 78., 0., 2.)
        z = np.array([1j*np.pi])
        mt, s2 = two_level(z, 1., r.u, r.bath, r.hybrid, r.n)
        s = interpolate(z, s2, 1., r.u, r.mu, mt, r.n, r.pair, r.n)
        self.assertTrue(39 < abs(s[0]-r.sigma(z)[0]) < 40)
        self.assertGreater(r.pair, pair_min(r.n))

    def test_dispersive_kernel_and_tail(self):
        u, beta, e, v = 24., .7, .8, 2.1
        r = solve(8, beta, u, 28., e, v)
        errors = []
        for size in (64, 128, 256, 512):
            m = Matsubara(beta, size)
            z = m.z
            mt, expected = two_level(z, beta, u, e, v, r.n)
            g0 = 1/(z+mt-v**2/(z-e))
            self.assertAlmostEqual(m.occ(g0), r.n, places=8)
            errors.append(abs(m.sigma2(g0, mt, v*v, u)-expected).max())
        self.assertLess(errors[-1], 1e-8)
        self.assertLess(errors[-1], errors[0]/(512/64)**2)
        g = r.green(z)
        pair = r.n*r.n + m.trace(r.sigma(z)*g)/(7*u)
        self.assertAlmostEqual(pair, r.pair, places=9)

    def test_passivity_and_moment(self):
        u, beta, n, d = 58.16, 1., .66, .42
        z = np.r_[np.linspace(-90, 90, 137)+.003j, 1e9j]
        poles = np.array([-8., .2, 17.])
        w = np.array([.55, .25, .2])
        n0 = w@expit(-beta*poles)
        s2 = discrete_second(z, beta, u, poles, w)
        s = interpolate(z, s2, beta, u, 77., 10., n, d, n0)
        self.assertLess(s.imag.max(), 0)
        self.assertAlmostEqual((s[-1]*z[-1]).real, moment(n, d, u), places=7)
        with self.assertRaises(ValueError):
            discrete_second(z, beta, u, poles, w*1.01)
        with self.assertRaises(ValueError):
            interpolate(z, s2, beta, u, 77., 10., .5, .001, n0)


class LatticeChecks(unittest.TestCase):
    def test_projectors_match_unreduced_dense(self):
        for p in [Model(), replace(Model(), theta=1.08, gamma=-17.2, prime=1415.)]:
            for length in [1, 4, 6, 11]:
                k, weights = mesh(p, length)
                self.assertEqual(len(k), 1+3*length*(length+1))
                self.assertAlmostEqual(weights.sum(), 1.)
                h = hamiltonian(p, k)
                dense = Lattice(h, weights, reduce=False)
                reduced = Lattice(h, weights)
                f = np.array([.23+1j, 4j, -4.+.25j, 32+1j])
                c = np.array([1.+.1j, -8.+3j, 2j, 12+1j])
                np.testing.assert_allclose(reduced.green(f, c), dense.direct(f, c), atol=1e-12)
                np.testing.assert_allclose(reduced.variance, dense.variance, rtol=1e-12)

    def test_free_filling(self):
        p = replace(Model(), u=0., v=0., w=0.)
        lat = Lattice.build(p, 4, reduce=False)
        q = Problem(p, lat, 1., 512, broadening=0.)
        state, info, _ = q.solve(.8)
        self.assertTrue(info["converged"])
        np.testing.assert_array_equal(state.sigma, 0.)
        occ = expit(info["mu"]-np.linalg.eigvalsh(lat.h))
        self.assertAlmostEqual(4*(lat.weights @ occ.sum(axis=1))-12, .8, places=6)
        self.assertAlmostEqual(info["pair"], info["nf"]**2)
        self.assertLess(info["charge_error"], 1e-8)

    def test_particle_hole(self):
        p = Model()
        q = Problem(p, Lattice.build(p, 4), 1., 256)
        a, b = [q.solve(t)[1] for t in (-.4, .4)]
        self.assertTrue(a["converged"] and b["converged"])
        self.assertAlmostEqual(a["mu"], -b["mu"], places=6)
        self.assertAlmostEqual(a["nf"]+b["nf"], 1., places=7)
        self.assertAlmostEqual(a["margin"], b["margin"], places=7)

    def test_time_bath_against_exact_householder_star(self):
        # The f trace of a finite noninteracting lattice has known Lehmann poles.
        # Rotate their weight vector onto one impurity, diagonalize its complement.
        lat = Lattice.build(Model(), 1, reduce=False)
        beta, level, mc = .5, 2., 4.
        h = lat.h - np.diag([level]*2 + [mc]*4)
        e, v = np.linalg.eigh(h)
        w = lat.weights[:, None]*(abs(v[:, :2])**2).sum(axis=1)/2
        vec = np.sqrt(w.ravel())
        vec[0] -= 1
        rot = np.eye(vec.size)-2*np.outer(vec, vec)/(vec@vec)
        star = (rot * e.ravel()) @ rot.T
        self.assertAlmostEqual(star[0, 0], -level, places=10)
        be, bv = np.linalg.eigh(star[1:, 1:])
        exact = discrete_bath(beta, be, bv.T @ star[1:, 0], 8192)
        table, _, _, checks = time_bath(lat, beta, mc, 0., level, np.zeros(64, complex), 0., 8192)
        np.testing.assert_allclose(table, exact, atol=2e-5, rtol=1e-8)
        self.assertLess(checks["bath_mass_error"], 1e-8)
        self.assertLess(checks["low_error"], 1e-4)


if __name__ == "__main__":
    unittest.main()
