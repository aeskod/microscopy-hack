"""Controls for the coupled lattice proof, its arithmetic, and failure detection."""
from copy import deepcopy
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import zeta

from cascade_science.affine_disks import A, U
from cascade_science.coupled_bounds import kernel_coefficients, missing
from cascade_science.degree_bounds import INV, index_test
from cascade_science.hexagon_bounds import PI
from cascade_science.ipt_box import C, I, ONE, SCALE, ZERO
from cascade_science.ipt_neighborhood import rational_center
from cascade_science.mesh_bounds import integrate_mesh, invariants, orbits
from cascade_science.thermal_jets import center, even_kernel
from cascade_science.thermal_polynomial import UNIT
from cascade_science.thf_reference import Lattice, Model, mesh

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]/"scripts"), *sys.path]):
    from science_ipt_degree import basic, validate_moments
    from science_ipt_degreecheck import replay


class ArithmeticTests(unittest.TestCase):
    def test_affine_real_and_imaginary_share_variables(self):
        radii = [U//16, U//32]
        a = A.var(radii, 0, I.of("0.2345678901234567890"))
        b = A.var(radii, 1, imaginary=True)
        result = ((a+b)*(1-a)+b*b)/(a+b+2)
        for x, y in product([-1, Q(-3, 8), 0, 1], repeat=2):
            p, q = Q("0.2345678901234567890")+x*Q(1, 16), y*Q(1, 32)
            den = (2+p)**2+q*q
            c, d = p*(1-p)-q*q, q*(1-p)
            re, im = (c*(2+p)+d*q)/den, (d*(2+p)-c*q)/den
            r = U*re-result.x-result.d[0][0]*x-result.d[1][0]*y
            s = U*im-result.y-result.d[0][1]*x-result.d[1][1]*y
            self.assertLessEqual(r*r+s*s, result.err**2)
        with self.assertRaises(ArithmeticError):
            b.inv()

    def test_tail_integrals_and_mass_hypotheses(self):
        beta, n = Q(8, 7), 117
        powers = missing(I.of(beta), n)
        for p in range(2, 7):
            exact = 2/float(beta)*(float(beta)/(2*np.pi))**p*zeta(p, n+.5)
            lo, hi = map(float, powers[p].fractions())
            self.assertLessEqual(lo, exact*(1+2.e-15))
            self.assertGreaterEqual(hi, exact*(1-2.e-15))
        validate_moments(I.of(720), [(-13, 720)], I.of(13), I.of(9000))
        for lines in [[(-13, 721)], [(-17, 720)], [(-1000, 360), (974, 360)]]:
            with self.assertRaises(ArithmeticError):
                validate_moments(I.of(720), lines, I.of(13), I.of(9000))

    def test_mesh_masses_and_resolvent(self):
        p = Model(theta=1.06, gamma=-26.184, m=2.528, velocity=-4335., prime=1633., lam=.339)
        for size in (1, 6, 12):
            k, wk = mesh(p, size)
            full = Lattice.build(p, size, False)
            mass, k2 = invariants(size)
            radius = 2*1.703*np.sin(np.deg2rad(p.theta)/2)
            self.assertEqual(sum(w for _, _, w in orbits(size)), 1)
            self.assertAlmostEqual(mass.a/SCALE, full.variance, places=10)
            self.assertAlmostEqual(k2.a/SCALE, wk @ (abs(k)/radius)**2, places=14)
            f, c = 2+32j, 13+4j
            vals = integrate_mesh(C(I.of(2), I.of(32)), C(I.of(13), I.of(4)), size)
            g = full.green(np.array([f]), np.array([c]))
            np.testing.assert_allclose([complex(v.re.a/SCALE, v.im.a/SCALE) for v in vals[:2]],
                                       np.ravel(g), rtol=0, atol=1.e-14)


class KernelTests(unittest.TestCase):
    def test_integration_rounding_is_on_real_axis(self):
        a, _ = even_kernel([(0, UNIT)], 1)
        # p(x) = -1/2 + 2 sin(pi x). 2 int p(x)^2 = 9/2 - 8/pi.
        exact = 9*ONE/2-8*ONE/PI
        self.assertLessEqual(a[0].re.a, exact.a)
        self.assertGreaterEqual(a[0].re.b, exact.b)
        self.assertEqual(a[0].im, ZERO)

    def test_atomic_level_derivative(self):
        t = center(ONE, ZERO, [C(ZERO)]*80, 4, 3, cap=0)
        for i, d in enumerate(t["dm"]):
            a = 1/(4*((2*i+1)*np.pi)**2)
            self.assertLessEqual(d.re.a/SCALE, a)
            self.assertGreaterEqual(d.re.b/SCALE, a)
            self.assertLessEqual(d.im.a, 0)
            self.assertGreaterEqual(d.im.b, 0)

    def test_two_real_coordinates_against_time_differentiation(self):
        count, low = 5, 4
        bath = [(Q(-4, 5), Q(1)), (Q(3, 2), Q(1, 4))]
        delta = rational_center(ONE, bath, 384)
        t = center(ONE, I.of(".3"), delta, count, low, cap=2)
        g = SimpleNamespace(size=count, thermal=t)
        derivatives = kernel_coefficients(g, low)
        e, v = np.linalg.eigh([[-.3, 1., .5], [1., -.8, 0.], [.5, 0., 1.5]])
        w = (2*np.arange(count)+1)*np.pi

        def base(x):
            return -v[0]**2 @ (np.exp(-x*e)/(1+np.exp(-e)))

        for i in (0, low-1):
            a = (v[0]**2 @ (1/(1j*w[i]-e)))**2
            for axis in (0, 1):
                def shift(x):
                    return 2*(a*1j**axis*np.exp(-1j*w[i]*x)).real

                def variation(x):
                    d = 2*base(x)*base(1-x)*shift(x)+base(x)**2*shift(1-x)
                    return np.exp(1j*w*x)*d

                true, _ = quad_vec(variation, 0., 1., epsabs=1.e-13)
                for row, exact in zip(derivatives, true, strict=True):
                    z = row[4+2*i+axis]
                    for value, comp in ((z.re, exact.real), (z.im, exact.imag)):
                        self.assertLessEqual(value.a/SCALE, comp)
                        self.assertGreaterEqual(value.b/SCALE, comp)
                        self.assertLess((value.b-value.a)/SCALE, .0001)


class DegreeTests(unittest.TestCase):
    @staticmethod
    def example(probe=False):
        radii = [U]*6
        x = [A.var(radii, j) for j in range(6)]
        eq = [x[0]+x[4]*I.of(".3"), x[1], x[2], x[3]-I.of(".1")]
        update = [x[0]*I.of(".4")+x[4]*I.of(".55"), x[5]*I.of(".85")]
        anchor, spans, ok = index_test(eq, update, radii, 10, probe)
        return dict(affine_scale=U, interval_scale=SCALE, inverse_scale=INV, radii=radii, negative=True,
                    anchor=anchor, coverage=spans, degree=ok, equations=list(map(basic, eq)),
                    image=list(map(basic, update)))

    def test_cover_and_mutations(self):
        w = self.example()
        rows = replay(w)
        self.assertTrue(all(r["numerator"] < r["denominator"] for r in rows))
        with self.assertRaises(ArithmeticError):
            replay(dict(w, coverage=w["coverage"][:-1]))
        broken = deepcopy(w)
        broken["coverage"][0]["inverse"][3][3] = 0
        with self.assertRaises(ArithmeticError):
            replay(broken)
        invalid = deepcopy(w)
        invalid["image"][0]["error"] = U
        with self.assertRaises(ArithmeticError):
            replay(invalid)
        with self.assertRaises(ValueError):
            replay(self.example(True))

    def test_boundary_is_not_success(self):
        r = [U]*6
        x = [A.var(r, i) for i in range(6)]
        a, _, ok = index_test([x[0]+1, *x[1:4]], [x[4]*0, x[5]*0], r, 4)
        self.assertFalse(a["ok"])
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
