"""Coupled, nested and independently perturbed nonlinear equations."""
import unittest

import numpy as np
from scipy.linalg import lu_factor

from cascade_science.hexagon_rules import lattice
from cascade_science.ipt_response import Differential, Equation, Perturbation, pack, refine, unpack, variance_lead
from cascade_science.radial import Hexagon
from cascade_science.spline_integral import SplineGrid
from cascade_science.thf_reference import Model, Problem


class Coupled(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Model()
        cls.nu = .36
        cls.q = Problem(cls.p, Hexagon(cls.p, 160, False), 1., 128)
        cls.q.grid = SplineGrid(1., 128)
        st, r, _ = cls.q.solve(cls.nu, mix=.2, maxit=350, tol=1.e-8)
        if not r["converged"]:
            raise AssertionError("Missing independent comparison")
        cls.st, cls.row = st, r
        cls.eq, _ = refine(cls.q, cls.nu, pack(st))
        cls.diff = Differential(cls.eq)
        cls.mat = cls.diff.matrix()
        cls.lu = lu_factor(cls.mat)

    def test_nested_and_coupled(self):
        e = self.eq
        self.assertLess(np.max(abs(e.r)), 4.e-10)
        np.testing.assert_allclose(e.observables(), [self.row[k] for k in ("mu", "nf", "pair", "midpoint")],
                                   atol=5.e-8, rtol=0)
        _, r = self.q.step(self.nu, unpack(e.x))
        self.assertLess(max(r["ds"], 40*r["dvf"]), 1.e-8)

    def test_differential_off_shell(self):
        rng = np.random.default_rng(50143)
        e = Equation(self.q, self.nu+.004, self.eq.x+.001*rng.normal(size=len(self.eq.x)))
        d = Differential(e)
        directions = rng.normal(size=(6, len(e.x)))
        r, obs = d.apply(directions, dnu=.4)
        h = 1.e-5
        for v, a, b in zip(directions, r, obs, strict=True):
            lo = Equation(self.q, e.nu-.4*h, e.x-h*v)
            hi = Equation(self.q, e.nu+.4*h, e.x+h*v)
            np.testing.assert_allclose((hi.r-lo.r)/(2*h), a, rtol=1.e-5, atol=2.e-6)
            np.testing.assert_allclose((hi.observables()-lo.observables())/(2*h), b, rtol=1.e-5, atol=1.e-7)
        v = directions[0]
        np.testing.assert_allclose(self.mat@v, self.diff.apply(v)[0][0], atol=5.e-10, rtol=1.e-9)

    def test_continuation_tangent(self):
        h = 2.e-5
        dx, dy = self.diff.response(self.lu, dnu=1.)
        a, b = [refine(self.q, self.nu+k, self.eq.x, self.lu, tol=3.e-11)[0] for k in (-h, h)]
        np.testing.assert_allclose(dx, (b.x-a.x)/(2*h), rtol=5.e-5, atol=1.e-6)
        np.testing.assert_allclose(dy, (b.observables()-a.observables())/(2*h), rtol=1.e-5, atol=1.e-7)

    def test_variance_and_spatial_tangent(self):
        delta = Perturbation.mesh(self.eq)
        _, dy = self.diff.response(self.lu, extra=delta)
        n = 96
        lat = lattice(self.p, n, "vertices")
        approx = (lat.variance-self.q.lattice.variance)*n*n
        self.assertLess(abs(approx/variance_lead(self.p)-1), .001)
        q = Problem(self.p, lat, 1., 128)
        q.grid = self.q.grid
        eq = refine(q, self.nu, self.eq.x, self.lu)[0]
        np.testing.assert_allclose((eq.observables()-self.eq.observables())*n*n, dy, rtol=.01, atol=1.e-6)

    def test_errors(self):
        with self.assertRaises(ValueError):
            Equation(Problem(self.p, self.q.lattice, 1., 128), self.nu, self.eq.x)
        with self.assertRaises(ValueError):
            Equation(self.q, self.nu, self.eq.x[1:])
        with self.assertRaises(ValueError):
            self.diff.matrix(0)
        with self.assertRaises(ValueError):
            Differential(self.eq, 0)


if __name__ == "__main__":
    unittest.main()
