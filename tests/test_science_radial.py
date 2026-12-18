"""Tests of continuous hexagonal integration independent of the axial mesh."""
from dataclasses import replace
import unittest

import numpy as np
from scipy.special import roots_legendre

from cascade_science.radial import Hexagon
from cascade_science.thf_reference import Model, Lattice, hamiltonian


def cartesian(model, order, f, c):
    # Two opposite triangles represent all six by C3. No derivatives or azimuthal formula.
    y, w = roots_legendre(order)
    x = (1+y[:, None])/2
    k = 2*1.703*np.sin(np.deg2rad(model.theta)/2)*x*(np.sqrt(3)+1j*y)/2
    weights = .25*np.outer(w, w)*x
    h = hamiltonian(model, np.r_[k.ravel(), -k.ravel()])
    data = []
    for a, b in zip(f, c, strict=True):
        inv = np.linalg.inv(np.diag([a, a, b, b, b, b])-h)
        g = np.tile(weights.ravel(), 2) @ inv.diagonal(axis1=1, axis2=2)
        data.append([np.mean(g[:2]), np.mean(g[2:])])
    return np.asarray(data).T


class TestPolar(unittest.TestCase):
    def test_determinant(self):
        rng, p = np.random.default_rng(971), Model()
        r, angle = rng.uniform(0, .028, 500), rng.uniform(-np.pi, np.pi, 500)
        f, c = rng.uniform(-95, 95, (2, len(r))) + 1j*rng.uniform(.2, 30, (2, len(r)))
        mat = -hamiltonian(p, r*np.exp(1j*angle))
        j = np.arange(6)
        mat[:, j, j] += np.array([f]*2 + [c]*4).T
        radius = 2*1.703*np.sin(np.deg2rad(p.theta)/2)
        g = np.exp(-(p.lam*4*np.pi*r/(3*radius))**2)
        a = g*(p.gamma**2+(p.prime*r)**2)
        b = 2*g*p.gamma*p.prime*r
        d, e = (p.velocity*r)**2, c*c-p.m**2
        det = (f**2*((c*c-d)**2-p.m**2*c*c)+2*a*f*c*(d-e)
               +(a*a-b*b)*e-2*f*p.m*d*b*np.cos(3*angle))
        np.testing.assert_allclose(det, np.linalg.det(mat), rtol=2.e-12)

    def test_cartesian(self):
        p = Model()
        f = np.array([-83+10j, -15+14j, .3+15j, 32+28j, 70+18j])
        c = np.array([78+12j, -40+21j, 5+15j, -114+20j, 27+18j])
        np.testing.assert_allclose(Hexagon(p, 112, False).green(f, c),
                                   cartesian(p, 144, f, c), atol=2.e-12, rtol=0)

    def test_isotropic_and_decoupled(self):
        for change in [dict(m=0.), dict(prime=0.), dict(velocity=0.), dict(gamma=0.)]:
            p = replace(Model(), **change)
            f, c = np.array([17+24j]), np.array([-9+26j])
            np.testing.assert_allclose(Hexagon(p, 60).green(f, c), cartesian(p, 66, f, c),
                                       rtol=0, atol=1.e-12)
        q = Hexagon(replace(Model(), gamma=0., velocity=0., prime=0., m=0.), 48)
        f, c = np.array([-.03+.04j, .2+5j]), np.array([4+4j, -6+9j])
        np.testing.assert_allclose(q.green(f, c), [1/f, 1/c], atol=2.e-13, rtol=0)

    def test_reduced(self):
        rng, p = np.random.default_rng(2108), Model()
        y = np.geomspace(3.14, 6000, 128)
        f, c = rng.uniform(-180, 180, (2, len(y))) + 1j*y
        q = Hexagon(p, 256)
        self.assertAlmostEqual(q.area, 1., places=12)
        g = q.green(f, c)
        fine = Hexagon(p, 640, False).green(f, c)
        np.testing.assert_allclose(g, fine, rtol=0, atol=1.e-10)
        self.assertTrue(np.all(np.imag(g) < 0))
        np.testing.assert_allclose(q.green(-f.conj(), -c.conj()), -np.conj(g), atol=2.e-14)

    def test_uniform_mesh_and_moment(self):
        p = Model()
        z = np.array([12+35j, 5+15j])
        q = Hexagon(p, 128)
        g = np.array(q.green(z, z))
        err = [np.max(abs(np.array(Lattice.build(p, n).green(z, z))-g)) for n in [16, 32, 64]]
        self.assertLess(err[2], .09*err[0])
        x = np.array([1.e5j])
        moment = x**3*(q.green(x, x)[0]-1/x)
        np.testing.assert_allclose(moment, q.variance, rtol=4.e-6)

    def test_input(self):
        q = Hexagon(Model(), 64)
        for a, b in [([1j], [-1j]), ([np.nan+1j], [1j]), (1j, 1j), ([1j, 2j], [1j])]:
            with self.assertRaises(ValueError):
                q.green(a, b)
        with self.assertRaises(ValueError):
            Hexagon(Model(), 0)
