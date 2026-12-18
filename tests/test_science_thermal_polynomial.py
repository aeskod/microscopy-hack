"""Cross-check the Fourier enclosures against independent finite spectra."""
import unittest
from fractions import Fraction as Q
from itertools import product

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import expit

from cascade_science.ipt_box import C, I, ONE, SCALE, ZERO, example
from cascade_science.ipt_exclusion import mass_range
from cascade_science.ipt_neighborhood import (Family, ThermalSlab, exclusion, family,
                                              rational_center, static, validate)
from cascade_science.thermal_polynomial import UNIT, ThermalGrid, harmonics, product_int
from cascade_science.two_pole import Bath, Problem


def spectrum(beta, lines, m, count):
    """The Lehmann sum before division by n(1-n), independent of the time grid."""
    h = np.diag([-float(m)]+[float(e) for e, _ in lines])
    h[1:, 0] = h[0, 1:] = np.sqrt([float(w) for _, w in lines])
    e, v = np.linalg.eigh(h)
    filled = v[0]**2*expit(-beta*e)
    empty = v[0]**2*expit(beta*e)
    z = 1j*np.pi*(2*np.arange(count)+1)/beta
    values = np.zeros_like(z)
    for i, j, k in product(range(len(e)), repeat=3):
        residue = filled[i]*filled[j]*empty[k]+empty[i]*empty[j]*filled[k]
        values += residue/(z-e[i]-e[j]+e[k])
    return filled.sum(), values


class ThermalTests(unittest.TestCase):
    def contains(self, box, value):
        low, high = box.fractions()
        self.assertLessEqual(low, value)
        self.assertGreaterEqual(high, value)

    def test_signed_integer_packing_at_byte_boundaries(self):
        for k in (0, 1, 127, 128, 255, 256, 32767, 32768, 2**201+7):
            for a, b in [([-k, k], [1]), ([-k]*4, [k]*4),
                         ([k, 0, -1, k], [-k, 1, 0, -k, -k, k])]:
                result = [0]*(len(a)+len(b)-1)
                for i, left in enumerate(a):
                    for j, right in enumerate(b):
                        result[i+j] += left*right
                self.assertEqual(product_int(a, b), result)
                self.assertEqual(product_int(b, a), result)

    def test_zero_level_atom_and_fourier_sign(self):
        beta = Q(3, 4)
        grid = ThermalGrid(I.of(beta), ZERO, [C(ZERO)]*16, 16)
        occ, coeff, _ = grid.at(0)
        self.assertEqual(occ, ONE/2)
        # G0(tau)=-1/2 on (0,beta), so the triple is 1/(4 i omega).
        pi = Q("3.1415926535897932384626433832795028841971693993751")
        for j, value in enumerate(coeff):
            self.contains(value.re, 0)
            self.contains(value.im, -beta/(4*(2*j+1)*pi))
            self.assertLess(value.im.b, 0)

    def test_last_harmonic_against_continuous_time_integral(self):
        # Include the highest odd mode. A cyclic convolution could fold its
        # cube back onto one of the frequencies under test.
        half = [(UNIT//8, UNIT//16), (-UNIT//32, 0), (0, 0), (UNIT//4, -UNIT//8)]
        omega = np.pi*(2*np.arange(len(half))+1)
        coef = np.array([complex(x, y)/UNIT for x, y in half])

        def p(x):
            return -.5+2*np.real(coef @ np.exp(-1j*omega*x))

        expected, _ = quad_vec(lambda x: np.exp(1j*omega*x)*p(x)**2*p(1-x),
                               0., 1., epsabs=1.e-14, epsrel=1.e-14)
        for v, ref in zip(harmonics(half, len(half)), expected, strict=True):
            for box, component in ((v.re, ref.real), (v.im, ref.imag)):
                self.assertLess(abs((box.a+box.b)/(2*SCALE)-component), 1.e-14)
                self.assertLess(box.b-box.a, SCALE//10**12)

    def test_interpolated_cells_contain_lehmann_sums(self):
        beta, count = Q(3, 4), 12
        lines = [(Q(-2), Q(9, 25)), (Q(5, 4), Q(9, 4))]
        delta = rational_center(I.of(beta), lines, 64)
        grid = ThermalGrid(I.of(beta), I.of(sum(w for _, w in lines)), delta, count)
        for j in (-3, 2):
            interval = I.of(Q(j, 8), Q(j+1, 8))
            whole = grid.thermal(j, interval)
            for offset in (Q(0), Q(2, 5), Q(1)):
                m = (j+offset)/8
                n, exact = spectrum(float(beta), lines, m, count)
                point = grid.thermal(j, I.of(m))
                self.assertLess(point[0].b-point[0].a, SCALE//10000)
                for occ, kernel in (whole, point):
                    self.contains(occ, Q(float(n)))
                    for box, v in zip(kernel, exact, strict=True):
                        self.contains(box.re, Q(float(v.real)))
                        self.contains(box.im, Q(float(v.imag)))
                for v in point[1]:
                    self.assertLess(max(v.re.b-v.re.a, v.im.b-v.im.a), SCALE//1000)
            with self.assertRaises(ValueError):
                grid.thermal(j, I.of(Q(j+1, 8)+Q(1, 100000)))

    def test_positive_radius_admits_an_extra_bath_level(self):
        case = dict(beta="1", u="58.16", mu="94", shift=["0", "16"], norm=2,
                    lines=[["-1", "1"], ["1", "1"]])
        d, _ = family(case, size=48, radius=Q(1, 1000))
        lines = [(Q(-1), Q(1)), (Q(1), Q(1)), (Q(-2), Q(1, 500))]
        for box, point in zip(d.delta, rational_center(ONE, lines, 48), strict=True):
            for outer, inner in ((box.re, point.re), (box.im, point.im)):
                self.assertLessEqual(outer.a, inner.a)
                self.assertGreaterEqual(outer.b, inner.b)
        n, values, _ = ThermalGrid(ONE, I.of(d.norm**2), d.delta, 5).at(2)
        occ, exact = spectrum(1., lines, Q(1, 4), 5)
        self.contains(n, Q(float(occ)))
        for v, ref in zip(values, exact, strict=True):
            self.contains(v.re, Q(float(ref.real)))
            self.contains(v.im, Q(float(ref.imag)))

    def test_insufficient_resolution_does_not_certify(self):
        case = dict(beta="1", u="58.16", mu="94", shift=["15", "15"], norm=2,
                    lines=[["-1", "1"], ["1", "1"]])
        d, _ = family(case, size=32)
        region, rows, ok, _ = exclusion(d, count=1, depth=0, mass_depth=0,
                                         pieces=1, denominator=1)
        self.assertFalse(ok)
        self.assertTrue(any(r["reason"] == "undecided" for r in rows))
        with self.assertRaises(ArithmeticError):
            validate(region, rows[1:])
        with self.assertRaises(ValueError):
            family(dict(case, norm=1), size=32)

    def test_mass_tail_and_relaxation_against_finite_baths(self):
        for rounded in (True, False):
            d, (m, x), _ = example(simple=rounded)
            lines = [(e, v*v) for e, v in zip(d.energy, d.coupling, strict=True)]
            delta = rational_center(d.beta, lines, 128)
            fam = Family(d.beta, d.u, d.mu, d.shift, 16, delta)
            grid = ThermalGrid(d.beta, I.of(256), delta, 32)
            width = Q(1, 10**10)
            mt = I.of(Q(m)-width, Q(m)+width)
            n, values = grid.thermal(Q(m)*8//1, mt)
            inputs = fam, mt, n, values, static(fam, 32, 1)
            plain, sharp = ThermalSlab(*inputs), ThermalSlab(*inputs, sharpen=True)
            beta, u, mu, shift = (a.a/SCALE for a in (d.beta, d.u, d.mu, d.shift))
            bath = Bath(np.array([float(e) for e, _ in lines]), np.array([float(w) for _, w in lines]))
            reference = Problem(8, beta, u, mu, bath, shift)
            occ = spectrum(beta, lines, m, 1)[0]
            for mass in ("0", ".1", x, ".5", "1"):
                a, b = plain.mass(I.of(mass)), sharp.mass(I.of(mass))
                charge, residual = reference.update(occ, float(mass)).residual
                self.contains(sharp.charge(I.of(mass)), Q(float(charge)))
                self.contains(b, Q(float(residual)))
                self.assertEqual(a.a, b.a)
                if mass == "0":
                    self.assertEqual(a, b)
                else:
                    self.assertLess(b.b, a.b)
            eps = Q(1, 1000)
            normal, relaxed = mass_range(n), mass_range(n, eps)
            self.assertEqual(normal.b, relaxed.b)
            self.assertLessEqual(abs((normal.a-relaxed.a)-42*eps*SCALE), 1)
            cover = [dict(mt=mt, n=n, reason="covered", cells=sharp.exclude())]
            self.assertTrue(validate(dict(mt=mt, n=n), cover))
            with self.assertRaises(ArithmeticError):
                validate(dict(mt=mt, n=n), cover, pair_relax=eps)
            # Allowing a deficit larger than that of the known root must
            # include its mass again and leave a non-excluded region.
            permissive = Q(3, 1000)
            self.contains(mass_range(n, permissive), Q(x))
            self.assertFalse(sharp.exclude(pair_relax=permissive))
            with self.assertRaises(ValueError):
                mass_range(n, -eps)


if __name__ == "__main__":
    unittest.main()
