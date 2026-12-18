import unittest
from dataclasses import replace

import numpy as np

from cascade_science.static_thf import D, KB, Material, Static, hex_rule, matrices


class TestStatic(unittest.TestCase):
    def setUp(self):
        self.p = Material()
        self.model = Static(self.p, 6)

    def test_geometry_and_symmetries(self):
        k, mass = hex_rule(self.p, 6)
        self.assertAlmostEqual(sum(mass), 1.)
        self.assertAlmostEqual(mass@abs(k)**2, 5*self.p.radius**2/12)
        self.assertAlmostEqual(sum(self.model.mass), 16.)
        self.assertAlmostEqual(self.p.splitting, 2.5404)
        self.assertAlmostEqual(self.p.l, 20.2067, delta=.001)
        h = matrices(self.p, k)
        np.testing.assert_allclose(h, h.conj().swapaxes(-1, -2))
        np.testing.assert_allclose(matrices(self.p, -k, -1), h.conj())
        q = np.diag([1, -1, 1, -1])
        np.testing.assert_allclose(q@h@q, -matrices(self.p, -k))

    def test_electron_hole(self):
        r = self.model.solve(1.2, 28.)
        s = self.model.solve(-1.2, 28.)
        for k in ("free", "sf", "sc"):
            self.assertAlmostEqual(getattr(r, k), getattr(s, k))
        for k in ("x", "y", "imbalance", "a", "b", "mu", "observable"):
            self.assertAlmostEqual(getattr(r, k), -getattr(s, k))

    def test_response_upper(self):
        x, b, t = .82, 6., 1.
        h = self.model.h+self.p.d*x*D
        en, u = np.linalg.eigh(h)
        p = u.conj().swapaxes(1, 2)@D@u
        r = self.model.bands(x, b, t)
        self.assertAlmostEqual(r.m, np.sum(self.model.mass*np.diagonal(p, axis1=1, axis2=2)
                                         .real.ravel()/(np.exp((en.ravel()-b)/t)+1)))
        h0 = 1.e-4
        l, q = [self.model.bands(x+z*h0, b, t) for z in (-1, 1)]
        self.assertAlmostEqual((q.y-l.y)/(2*h0), -self.p.d*r.cross)
        self.assertAlmostEqual((q.omega-l.omega)/(2*h0), self.p.d*r.m, places=6)
        slope = -(q.m-l.m)/(2*h0*self.p.d)
        self.assertGreaterEqual(slope, 0.)
        self.assertLessEqual(slope, r.bound)

    def test_stationarity_and_derivatives(self):
        nu, temp = .7, 22.
        r = self.model.solve(nu, temp)
        self.assertAlmostEqual(r.x+r.y, nu)
        self.assertAlmostEqual(r.mu, r.a+self.p.w*r.y+self.p.d*r.imbalance)
        z = [self.model.constrained(nu, temp, r.x+d) for d in (-1.e-5, 0., 1.e-5)]
        self.assertLess(z[1], min(z[0], z[-1]))
        self.assertAlmostEqual(z[1], r.free)
        a, b = [self.model.solve(nu+h, temp) for h in (-1.e-4, 1.e-4)]
        c, e = [self.model.solve(nu, temp+h) for h in (-.01, .01)]
        self.assertAlmostEqual((b.free-a.free)/2.e-4, r.mu, places=5)
        self.assertAlmostEqual((c.free-e.free)/(.02*KB), r.sf+r.sc, places=5)
        self.assertAlmostEqual((c.mu-e.mu)/(.02*KB), (b.sf+b.sc-a.sf-a.sc)/2.e-4, places=5)

    def test_uncoupled(self):
        s = Static(replace(self.p, wa=0., wb=0., l=0., strain=0.), order=5)
        r = s.solve(.4, 20.)
        self.assertAlmostEqual(r.a, r.b)
        self.assertAlmostEqual(r.observable, r.mu)
        self.assertGreater(r.y, 0.)
        for args in ((0, -2), (4.1, 20)):
            with self.assertRaises(ValueError):
                s.solve(*args)
