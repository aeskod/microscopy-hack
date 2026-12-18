"""Independent controls for the higher impurity moment witnesses."""
from fractions import Fraction as Q
from itertools import combinations
import unittest

import numpy as np
from scipy.special import expit

from cascade_science.charge_moments import (C, I, ONE, PI, ZERO, Entry, certify, choices, extrapolate,
                                            facets, hybrid_cap, moments, nodes, statistics, unpack)
from cascade_science.charge_trace import exact, observables, validate
from cascade_science.cthyb import _shells, discrete_bath, simulate
from cascade_science.exact_impurity import solve
from cascade_science.ipt_box import SCALE
from cascade_science.ipt_reference import Matsubara
from cascade_science.thf_reference import Lattice, Model


class ChargeRules(unittest.TestCase):
    def test_cubic_disk_error_accumulates_at_every_frequency(self):
        # Zero centers. Simultaneous real shifts attain n*(f+e*f²) in the sum
        # and purely imaginary shifts of opposite signs attain f+e*f² per node.
        for n in (4, 256, 512, 2048):
            zero = np.zeros(n, complex)
            e, f = Q(1, 4), Q(1, 2)
            values = unpack(statistics(zero, zero), ONE, ONE, e, f)
            one = f+e*f*f
            self.assertGreaterEqual(values.composite.b, 2*n*one*SCALE)
            self.assertLessEqual(values.composite.a, -2*n*one*SCALE)
            for node in values.data:
                self.assertGreaterEqual(node.composite.im.b, one*SCALE)
                self.assertLessEqual(node.composite.re.a, -one*SCALE)

    def test_all_nine_vertices_and_all_facets(self):
        incidence = {}
        for j, shell in enumerate(np.eye(9)):
            n = Q(j, 8)
            x = Q(j*(j-1), 56)
            v = Q(j*(j-1)*(j-2), 336)
            mass = 7*(n+6*x-7*n*n)
            r = 42*v+7*x-98*n*x+49*n**3-mass/2
            truth = observables(shell)
            data = facets(*map(I.of, (n, 7*(x-n*n), mass, r)))
            self.assertEqual(len(data), 14)
            for k, d in data.items():
                self.assertAlmostEqual(d.a/SCALE, truth[k], places=12)
                self.assertAlmostEqual(d.b/SCALE, truth[k], places=12)
                if not d.a > 0:
                    incidence.setdefault(k, []).append(j)
        cubic = []
        for roots in combinations(range(9), 3):
            values = np.prod(np.arange(9)[:, None]-np.array(roots), axis=1)
            if max(values) == 0 or min(values) == 0:
                cubic.append(list(roots))
        self.assertEqual(sorted(incidence.values()), sorted(cubic))
        self.assertEqual(len(cubic), 14)

    def test_strictly_stronger_than_the_pair_condition(self):
        n = ONE/4
        # Independent n,D but all the centered spectral mass unoccupied.
        mass = 7*n*(1-n)
        self.assertGreater(.25**2, 2/56)
        self.assertEqual(facets(n, ZERO, mass, -mass/2)["P2"], I.of(Q(-3, 64)))

    def test_multinode_rational_residual(self):
        m, beta = 41, Q(7, 8)
        powers, _ = moments(beta, m)
        z = Matsubara(float(beta), m).z
        for x in (-5000, -4, 0, 12, 403, 500000):
            entries = []
            for j in nodes(m):
                w = (2*j+1)*PI/I.of(beta)
                f = C(I.of(-x), -w)/(w*w+x*x)
                entries.append(Entry(j, w, f, f, f))
            trace = expit(-float(beta)*x)-.5-2/float(beta)*np.sum((1/(z-x)).real)
            for idx in choices(len(entries)):
                sub = [entries[i] for i in idx]
                r, a, b = extrapolate(sub, "green", powers)
                discarded = ONE
                for point in sub:
                    discarded = discarded*I.of(x*x)/(x*x+point.w*point.w)
                self.assertLessEqual((a+discarded-1).a, 0)
                self.assertGreaterEqual((a+discarded-1).b, 0)
                self.assertLessEqual((b-a*x).a, 0)
                self.assertGreaterEqual((b-a*x).b, 0)
                self.assertLessEqual(abs(trace-r.a/SCALE), (1-a.a/SCALE)/2+3.e-14)

    def test_hybridization_bound(self):
        for p in (Model(), Model(theta=1.2, lam=.303, gamma=-44., prime=2000.)):
            a = hybrid_cap(p.theta, p.gamma, p.prime, p.lam)
            self.assertGreater(a, Lattice.build(p, 12).variance)
            self.assertLess(a, 10000)

    def test_exact_explicit_trace_and_unrelated_reduction(self):
        for mu in (-58., 0., 87., 155.):
            params = (.81, 58.16, mu, -2.5, 11.)
            r = exact(*params)
            check, s, err = validate(r, *params)
            self.assertLess(max(map(abs, err.values())), 1.e-9)
            q = solve(8, *params)
            self.assertAlmostEqual(check["D"], q.pair, places=11)
            z = Matsubara(params[0], 256).z
            data = statistics(q.green(z), q.sigma(z))
            bound = certify(data, params[0], q.u, Q("1e-9"), Q("1e-5"), mu_f=q.mu, variance=121)
            for k, true in dict(**check, measured=s, required=s, difference=0.).items():
                self.assertLessEqual(bound[k].a/SCALE, true)
                self.assertGreaterEqual(bound[k].b/SCALE, true)

    def test_statistics_validity_and_unphysical_inputs(self):
        v = np.ones(12)*1j
        for g, s in [(v, v[:5]), (v, v+np.nan), (v[:2], v[:2])]:
            with self.assertRaises(ValueError):
                statistics(g, s)
        with self.assertRaises(ValueError):
            certify(statistics(v, v), 1, 1, -1, 1)
        with self.assertRaises(ValueError):
            certify(statistics(v, v), 1, 1, 0, 0, mu_f=0)

    def test_exact_state_with_512_simultaneous_displacements(self):
        grid = Matsubara(1., 512)
        angles = np.arange(512)*np.sqrt(2)
        for mu in (-61., 0., 87.):
            case = (1., 58.16, mu, -3., 12.)
            values, first, _ = validate(exact(*case), *case)
            q = solve(8, *case)
            for sign in (-1, 1):
                g = q.green(grid.z)+9.99e-9*np.exp(sign*1j*angles)
                s = q.sigma(grid.z)+9.99e-5*np.exp(-sign*2j*angles)
                result = certify(statistics(g, s), 1, q.u, "1e-8", ".0001", mu_f=mu+sign*.0099,
                                 emu=".01", variance=144)
                for k, ref in dict(**values, measured=first, required=first, difference=0.).items():
                    self.assertLessEqual(result[k].a/SCALE, ref)
                    self.assertGreaterEqual(result[k].b/SCALE, ref)


class DirectChargeSampling(unittest.TestCase):
    def test_ordered_measurement_including_wrap(self):
        # First color wraps. At tau=0 there are two occupied flavors.
        events = np.array([[.1, .5], [.2, .4], [0., 0.]])
        values = np.zeros(4)
        w = _shells(events, np.array([2, 2, 0]), np.array([1, 0, 1]), values)
        np.testing.assert_allclose(values, [0, .2, .8, 0], rtol=0, atol=1.e-15)
        self.assertEqual(w, 0.)
        values[:] = 0.
        w = _shells(events, np.array([2, 2, 0]), np.array([1, 0, 0]), values)
        np.testing.assert_allclose(values, [.2, .8, 0, 0], rtol=0, atol=1.e-15)
        self.assertEqual(w, -4.)

    def test_measurement_does_not_change_chain(self):
        bath = discrete_bath(1., [2.], [5.])
        opts = dict(seed=350, chains=3, blocks=5, draws=80, warm=200, skip=20, workers=2)
        a = simulate(1., 12., 6., bath, **opts)
        b = simulate(1., 12., 6., bath, measure_charge=True, **opts)
        np.testing.assert_array_equal(a.samples, b.samples)
        np.testing.assert_array_equal(a.green, b.green)
        moments = observables(b.shells)
        np.testing.assert_allclose(b.samples[:, :, 0], moments["n"], rtol=0, atol=1.e-10)
        np.testing.assert_allclose(b.samples[:, :, 1], moments["D"], rtol=0, atol=1.e-10)


if __name__ == "__main__":
    unittest.main()
