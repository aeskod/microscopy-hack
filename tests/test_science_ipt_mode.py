"""Check derivatives independently of the trajectory solver."""
import unittest

import numpy as np

from cascade_science.ipt_mode import ModeDerivative, atomic_slope
from cascade_science.ipt_reference import atomic_inverse
from cascade_science.ipt_response import Equation, pack
from cascade_science.radial import Hexagon
from cascade_science.spline_integral import SplineGrid
from cascade_science.thf_reference import Lattice, Model, Problem, State


class Slopes(unittest.TestCase):
    def test_thermal_transitions(self):
        z = 1j*np.pi*np.array([1, 3, 11, 155, 511])
        h = .002
        for n in (2, 8):
            for beta in (.2, 1.01):
                for m in (0., 23., 92., 208., 319., -500.):
                    f = lambda mu: atomic_inverse(z, beta, 58., mu, n)
                    d = (8*(f(m+h)-f(m-h))-(f(m+2*h)-f(m-2*h)))/(12*h)
                    np.testing.assert_allclose(atomic_slope(z, beta, 58., m, n), d, atol=2.e-7, rtol=1.e-7)

    def test_off_shell(self):
        p = Model()
        for lat in [Hexagon(p, 160), Lattice.build(p, 6)]:
            q = Problem(p, lat, 1., 128)
            q.grid = SplineGrid(1., 128)
            st = State(0., .4, .3, (.37*p.u)**2/q.grid.z)
            x = pack(st)
            nu = .02
            eq = Equation(q, nu, x)
            d = ModeDerivative(eq)
            dx = np.random.default_rng(408).normal(size=x.size)
            h = .00001
            plus, minus = [Equation(q, nu+t*.2, x+t*dx) for t in (h, -h)]
            dr, obs = d.apply(dx, dnu=.2)
            np.testing.assert_allclose(dr[0], (plus.r-minus.r)/(2*h), atol=3.e-6, rtol=1.e-5)
            np.testing.assert_allclose(obs[0], (plus.observables()-minus.observables())/(2*h),
                                       atol=1.e-6, rtol=1.e-5)
            with self.assertRaises(ValueError):
                ModeDerivative(eq, 0.)

    def test_two_flavor_symmetric(self):
        # The two-flavor normalized inverse is z + mu + U(n - 1/2).
        # At mu=0 its slope is 1 + U beta Var(M)/2.
        u = 14.
        for beta in (.1, 1., 4.):
            exact = 1+u*beta/(2*(1+np.exp(beta*u/2)))
            z = 1j*np.arange(1, 5)
            np.testing.assert_allclose(atomic_slope(z, beta, u, 0., 2), exact, atol=1.e-12)


if __name__ == "__main__":
    unittest.main()
