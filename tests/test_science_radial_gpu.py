"""Direct full-matrix controls for the CUDA angular integral on the real axis."""
import os
import unittest

import numpy as np
from scipy.special import roots_legendre

from cascade_science.radial import Hexagon, _nodes
from cascade_science.radial_gpu import Integrator, RealLattice, channels, nodes
from cascade_science.thf_reference import Lattice, Model, hamiltonian
from cascade_science.tunneling import local, matrix


def angular_lattice(p, n, q):
    """Direct Gaussian quadrature on all 12 arcs at each reference radius."""
    rho, w, tangent, _ = _nodes(n)
    radius = 2*1.703*np.sin(np.deg2rad(p.theta)/2)
    lo = np.arctan(tangent)/3
    high = np.pi/6
    t, s = roots_legendre(q)
    alpha = lo[:, None]+(high-lo[:, None])*(t+1)/2
    weight = (w*(1-lo/high))[:, None]*s/24
    z = np.concatenate([(radius*rho[:, None]*np.exp(1j*(k*np.pi/3+sign*alpha))).ravel()
                        for k in range(6) for sign in (-1, 1)])
    return Lattice(hamiltonian(p, z), np.tile(weight.ravel(), 12), reduce=False)


class Rules(unittest.TestCase):
    def test_controls(self):
        p = Model()
        for kw in (dict(order=36), dict(length=6)):
            a = nodes(p, **kw)
            self.assertAlmostEqual(a[0]@a[2], 1.)
            self.assertTrue(np.all(a[2:5] >= a[3:6]-1.e-14))
            g = (a[6]**2+a[7]**2)*a[2]
            ref = Hexagon(p, 36) if "order" in kw else Lattice.build(p, 6)
            self.assertAlmostEqual(a[0]@g, ref.variance)
        for kw in ({}, dict(length=0), dict(order=99, length=3), dict(order=-1)):
            with self.assertRaises(ValueError):
                nodes(p, **kw)


@unittest.skipUnless(os.getenv("RUN_GPU_TESTS") == "1", "requires CUDA")
class Angular(unittest.TestCase):
    def test_full_matrix(self):
        p = Model()
        f = np.array([2+5j, 4+17j, 70+6j, -5+10j, 30j])
        c = np.array([3+5j, -70+7j, 110+6j, 4+10j, 32j])
        for grid, ref in [(Integrator(p, length=6), Lattice.build(p, 6, False)),
                          (Integrator(p, order=34), angular_lattice(p, 34, 24))]:
            x = channels(grid.traces(f, c))
            np.testing.assert_allclose(x, local(ref, f, c), atol=3.e-12, rtol=0)
            self.assertGreater(np.linalg.eigvalsh(-matrix(x.imag)).min(), 0.)

    def test_small_damping(self):
        w = np.linspace(-300., 300., 2401)
        for p in (Model(), Model(m=0.), Model(prime=0.), Model(gamma=0.)):
            f, c = w-.37+1.e-6j, w+1j
            r = Integrator(p, order=320)
            a = r.green(f, c)
            b = Hexagon(p, 320, False).green(f, c)
            np.testing.assert_allclose(a, b, atol=5.e-12, rtol=1.e-11)
            with self.assertRaises(ValueError):
                r.traces(f, c.conj())

    def test_density_and_charge(self):
        p = Model()
        w = np.arange(-250., 251.)
        r = RealLattice(Integrator(p, length=5), w, .7, 1.)
        sig = 12/(w+3j)-.003j
        h = np.diag([4.]*8+[-3.5*p.u]*4)
        out = r.green_sum(5., sig, h, .5)
        g = local(Lattice.build(p, 5, False), w+5.-sig, w+1.+1j)
        dm = r.fdw@g.imag
        dm[[1, 3, 4]] += r.tail
        order = [2, 3, 4, 5, 0, 1]
        expected = matrix(dm)[order][:, order]
        valley = [0, 1, 4, 5, 8, 9]
        np.testing.assert_allclose(out["dm"][np.ix_(valley, valley)], expected, atol=1.e-11, rtol=0)
        self.assertAlmostEqual(out["nu"], 4*np.trace(expected)-12)
        self.assertAlmostEqual(out["nf"], dm[0])
        np.testing.assert_allclose(out["Gloc"][:, 8:], np.repeat(g[:, :1], 4, axis=1), atol=1.e-12)
        with self.assertRaises(ValueError):
            r.green_sum(5., sig, h+np.ones_like(h), .5)


if __name__ == "__main__":
    unittest.main()
