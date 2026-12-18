"""Check the continuous-zone certificates using direct dense matrices."""
from fractions import Fraction as Q
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

from cascade_science.hexagon_bounds import integrate, legendre, nodes, plan, variance
from cascade_science.ipt_box import C, I, ONE, SCALE
from cascade_science.lattice_jets import jets, kernel
from cascade_science.thf_reference import Model, hamiltonian


CONTROL = Model(theta=1.06, gamma=-26.184, m=2.528, velocity=-4335., prime=1633., lam=.339)
RADIUS = 2*1.703*np.sin(np.deg2rad(CONTROL.theta)/2)


def argument(z):
    return C(I.of(z.real), I.of(z.imag))


def dense_traces(k, f, c):
    """Differentiate (D-H)^(-1) by -G P G for each diagonal block projector."""
    g = np.linalg.inv(np.diag([f]*2+[c]*4)-hamiltonian(CONTROL, k))
    a, b = g[:, :2, :2], g[:, 2:, 2:]
    cross = g[:, :2, 2:] @ g[:, 2:, :2]
    return np.column_stack([np.trace(v, axis1=1, axis2=2)/n
                            for v, n in ((a, 2), (b, 4), (-a@a, 2), (-cross, 2), (-b@b, 4))])


def six_sectors(order):
    """All six triangles explicitly, without assuming folded trace symmetries."""
    q, w = roots_legendre(order)
    r, s = (q[:, None]+1)/2, (q+1)/2
    vertices = RADIUS*np.exp(1j*(np.arange(7)*np.pi/3+np.pi/6))
    k = np.concatenate([(r*((1-s)*a+s*b)).ravel() for a, b in zip(vertices[:-1], vertices[1:])])
    weights = np.tile((np.outer(w, w)*r/12).ravel(), 6)
    return k, weights


class HexagonTests(unittest.TestCase):
    def test_certified_legendre_moments(self):
        for n in (1, 2, 7, 14):
            rule = legendre(n)
            self.assertEqual(len(rule), n)
            powers = [ONE]*n
            for degree in range(2*n):
                value = sum(w*p for (_, w), p in zip(rule, powers, strict=True))
                exact = Q(1, degree+1)*SCALE
                self.assertLessEqual(value.a, exact)
                self.assertGreaterEqual(value.b, exact)
                self.assertLess(value.b-value.a, SCALE//10**18)
                powers = [x*p for (x, _), p in zip(rule, powers, strict=True)]
        with self.assertRaises(ValueError):
            legendre(0)

    def test_hybridization_moment_by_analytic_radial_integral(self):
        alpha = (CONTROL.lam*4*np.pi/3)**2

        def integral(phi):
            upper = alpha*3/(4*np.cos(phi)**2)
            constant = CONTROL.gamma**2*(-np.expm1(-upper))/(2*alpha)
            quadratic = (CONTROL.prime*RADIUS)**2*(1-(1+upper)*np.exp(-upper))/(2*alpha**2)
            return constant+quadratic

        ref = 6*quad(integral, -np.pi/6, np.pi/6)[0]/(3*np.sqrt(3)/2)
        bound = variance()
        self.assertLess(bound.a/SCALE, ref)
        self.assertGreater(bound.b/SCALE, ref)
        self.assertLess(bound.b-bound.a, SCALE//10000)
        self.assertLess(bound.b, 729*SCALE)

    def test_paired_kernel_against_dense_inverse_with_projectors(self):
        weight, *coeff = next(nodes(1, 1))
        self.assertLessEqual(weight.a, SCALE)
        self.assertGreaterEqual(weight.b, SCALE)
        k = RADIUS*(np.sqrt(3)/4+1j/8)*np.array([-1, 1])
        for f, c in ((-19+5j, 47+2j), (32+17j, -7+3j), (13+6000j, 14+6001j)):
            exact = dense_traces(k, f, c).mean(axis=0)
            result = kernel(argument(f), argument(c), *coeff)
            self.assertEqual(len(result), 5)
            for v, expected in zip(result, exact, strict=True):
                midpoint = complex(v.re.a+v.re.b, v.im.a+v.im.b)/(2*SCALE)
                self.assertLess(abs(midpoint-expected), 1.e-11*abs(expected))
                self.assertLess(max(v.re.b-v.re.a, v.im.b-v.im.a)/SCALE, 1.e-18)

    def test_high_frequency_interval_and_trace_normalization(self):
        k, weights = six_sectors(16)
        data = [(17+170j, -13+180j), (9+6200j, 14+6201j)]
        args = [(argument(f), argument(c)) for f, c in data]
        orders = tuple(map(max, zip(*(plan(*p)[0] for p in args))))
        scalar = integrate(args, orders)
        series = jets(args, orders)
        for (f, c), gf, values in zip(data, scalar, series, strict=True):
            expected = weights @ dense_traces(k, f, c)
            for z, ref in zip([gf, *values], [expected[0], *expected], strict=True):
                for v, component in ((z.re, ref.real), (z.im, ref.imag)):
                    self.assertLessEqual(v.a/SCALE, component)
                    self.assertGreaterEqual(v.b/SCALE, component)
                    # An under-resolved reciprocal at large damping can
                    # return a gigantic interval which still contains ref.
                    self.assertLess((v.b-v.a)/SCALE, 2.e-11)
            self.assertLess(gf.im.b, 0)

    def test_underresolved_inputs_fail_closed(self):
        pair = argument(16+200j), argument(8+180j)
        for fun in (jets, integrate):
            with self.assertRaises(ArithmeticError):
                fun([pair], (1, 1))
        with self.assertRaises(ValueError):
            plan(argument(1+.5j), pair[1])


if __name__ == "__main__":
    unittest.main()
