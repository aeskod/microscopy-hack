import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import expit

from cascade_science.ipt_contour import (Line, SecondOrder, completion, disk, fermi,
                                        panel, rational, reference, sine_weights)
from cascade_science.ipt_contour_root import Edges, Equilibrium
from cascade_science.ipt_reference import atom, discrete_second
from cascade_science.thf_reference import Lattice, Model


class ContourTests(unittest.TestCase):
    def test_strip_and_kernel(self):
        z = np.array([-2000., 0., 2000.])+.75j
        np.testing.assert_allclose(fermi(z, 1.)+fermi(-z, 1.), 1.)
        np.testing.assert_allclose(panel(z, 1., 0.).real, [0., .25/np.cos(.375)**2, 0.])
        with self.assertRaises(ValueError):
            Line(1., height=np.pi)
        with self.assertRaises(ValueError):
            Line(1.).response([0.], beta=5.)
        with self.assertRaises(ValueError):
            Line(1.).response([750.])
        with self.assertRaises(ValueError):
            Line(1., width=48.01)
        with self.assertRaises(ValueError):
            sine_weights(-1)

    def test_analytic_lockin(self):
        poles, p = np.array([-9.125, .35, 3.]), np.array([.2, .55, .25])
        line = Line(1., .75, .0625, 96.)
        bias = np.array([-11., -1., 2., 3.])
        beta = 1.92
        g = rational(line.z, poles, p)
        y = -(line.response(bias, beta=beta)@g).imag
        exact = []
        for b in bias:
            def derivative(t):
                thermal = beta/4/np.cosh(beta/2*(poles-b-np.sqrt(2.)*t))**2
                return (p@thermal)*np.sqrt(1.-t*t)*2/np.pi

            exact.append(quad(derivative, -1., 1., epsabs=1.e-13, epsrel=1.e-13)[0])
        np.testing.assert_allclose(y, exact, atol=3.e-14, rtol=0)
        # Analyticity alone does not resolve a nearby thermal pole.
        bad = Line(1., np.pi-1.e-4, .125, 64.)
        self.assertGreater(-np.imag(bad.response([0.], rms=0.)@(1/bad.z))[0], 1.e5)

    def test_corrected_endpoint(self):
        y = np.array([.1+.03j, -.89+.03j, 1.2+.03j])
        s = np.sin(y/2)**2
        for n in (1, 8, 32):
            v = np.sin(y[:, None]*np.arange(1, n+1))@sine_weights(n)
            bound = abs(np.sin(y))*abs(s)**n/(4*(1-abs(s)))
            self.assertTrue(np.all(abs(1/y-.5/np.tan(y/2)-v) <= bound+6e-15))
        with self.assertRaises(ValueError):
            sine_weights(3)[0] = 0.

    def test_almost_full_level(self):
        line = Line(1., 1., .0625, 96., 4)
        op = SecondOrder(line, 3., shift=40., variance=0.)
        val, r = op.evaluate(1/(line.z+40.))
        self.assertGreater(r["q"], 0.)
        np.testing.assert_allclose(val, 63*expit(-40.)/(line.z+40.), atol=1.e-29, rtol=2.e-11)

    def test_low_damping_failure(self):
        line = Line(1., 1.e-6, .5, 64.)
        op = SecondOrder(line, 3., shift=-.25, variance=0.)
        val, diag = op.evaluate(op.ref)
        self.assertEqual(diag["overflow"], 0.)
        self.assertGreater(val[line.z.real == 1.].imag[0], 0.)

    def test_unmatched_subtraction_and_triples(self):
        a, p = np.array([-21., .61, 10., 79.]), np.array([.2, .4, .3, .1])
        m = -a@p
        var = a**2@p-m*m
        off = -((a+m)**2*a@p)/var
        poles, weights = reference(m, var, off)
        for j in range(4):
            self.assertAlmostEqual(poles**j@weights, a**j@p, delta=1.e-9)
        line = Line(1., .875, .0625, 512., 3)
        op = SecondOrder(line, 3., shift=m, variance=var, offset=off, edge=12)
        g = rational(line.z, a, p)
        for val, sign in zip(op.amplitudes(g), (-1, 1), strict=True):
            expect = np.exp(-1j*line.t[:, None]*a)@(p*expit(sign*a))
            np.testing.assert_allclose(val, expect*line.decay, atol=1.e-11, rtol=0)
        ans, r = op.evaluate(g)
        self.assertAlmostEqual(r["total"], 1., delta=1.e-11)
        ok = abs(line.z.real) < 150
        exact = discrete_second(line.z[ok], 1., 3., a, p)
        np.testing.assert_allclose(ans[ok], exact, atol=2.e-9, rtol=0)

    def test_missing_half_lines(self):
        line = Line(1., 1., .25, 64.)
        _, _, sums = completion(line, 10, 80)
        j = np.arange(16000)
        t = np.array([0, 1, 2, 9, len(line.t)-1])
        x = line.width+line.step*j
        for p in [6, 9]:
            a = (line.width/x)**p
            a[0] *= .5
            expected = (np.exp(-1j*line.t[t, None]*x)@a)*line.step
            np.testing.assert_allclose(sums[1, p-4, t], expected, atol=2.e-8, rtol=0)
            np.testing.assert_allclose(sums[0, p-4, t], (-1)**p*expected.conj(), atol=2.e-8, rtol=0)

    def test_causal_transfer(self):
        a = np.array([-21., .61, 10., 79.])
        p = np.array([.2, .4, .3, .1])
        line = Line(1., .875, .0625, 768.)
        g = rational(line.z, a, p)
        w = Edges(line)
        tr, _ = w.traces(g, 1., a@p)
        self.assertAlmostEqual(tr, p@expit(-a), delta=2.e-10)
        v = rational(1j*np.pi*(2*np.arange(12)+1), a, p)
        np.testing.assert_allclose(w.matsubara(g, 1., 12, a@p), v, atol=4.e-12, rtol=0)
        self.assertTrue((abs(disk(g, np.ones_like(g.real))) <= 1.+1.e-15).all())

    def test_self_consistent_atom(self):
        # Decoupled f orbitals, neutral charge and no Hartree shifts.
        p = Model(u=8., w=0., v=0., gamma=0., prime=0., velocity=0., m=0.)
        line = Line(.9, 1., .0625, 192., 3)
        lat = Lattice.build(p, 1)
        q = Equilibrium(line, lat, p)
        e, log = atom(line.beta, p.u, 0.)
        x = np.array([0., 0., 0., (e**2@np.exp(log))/p.u**2])
        a, _, _ = q.solve(0., x+[0., 0., 0., .01], static_tol=2.e-9, tol=1.e-9)
        self.assertLess(a.record()["excess"], 0.)
        np.testing.assert_allclose(a.x, x, atol=1.e-8, rtol=0.)
        np.testing.assert_allclose(a.g, rational(line.z, e, np.exp(log)), atol=5.e-8, rtol=0.)


if __name__ == "__main__":
    unittest.main()
