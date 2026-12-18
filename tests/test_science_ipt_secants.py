"""Cross-checks of the secant proof and of the independent Fourier evaluation."""
from copy import deepcopy
from itertools import combinations
from math import comb
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre

from cascade_science.affine_disks import U
from cascade_science.atomic_jets import correction_derivative
from cascade_science.degree_bounds import INV
from cascade_science.ipt_box import C, I, ONE, SCALE, ZERO
from cascade_science.spline_integral import SplineGrid
from cascade_science.thermal_polynomial import UNIT
from cascade_science.thermal_secants import bath_response

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]/"scripts"), *sys.path]):
    from science_ipt_secant import validate
    from science_ipt_secantcheck import direction_bounds


class CubicTransform(unittest.TestCase):
    def test_polynomial_endpoints_all_modes(self):
        for beta, n in ((1., 64), (.43, 407), (1.0004, 4096)):
            grid = SplineGrid(beta, n)
            expected = -2/grid.z
            for k in range(4):
                if k:
                    expected = (-beta**k-k*expected)/grid.z
                np.testing.assert_allclose(grid.transform(grid.t**k), expected, rtol=0., atol=3.e-15)

    def test_segment_integrals_for_irregular_values(self):
        grid = SplineGrid(.631, 135)
        y = np.random.default_rng(81).normal(size=len(grid.t))
        spline = CubicSpline(grid.t, y)
        x, w = roots_legendre(22)
        t = grid.t[:-1, None]+grid.h*(1+x)/2
        val = spline(t)*w*(grid.h/2)
        expected = np.array([np.sum(val*np.exp(z*t)) for z in grid.z])
        np.testing.assert_allclose(grid.transform(y), expected, atol=2.e-14, rtol=1.e-12)


def direct_atomic(z, beta, q, u, dq, du):
    # Differentiate the original, ungrouped normalized atomic fraction.
    k = np.arange(9)-4
    a = np.array([comb(8, i) for i in range(9)])*np.exp(-beta*k*(u*k/2-q))
    b = a*beta*k*(dq-du*k/2)
    x, dx = a/a.sum(), (b-a*b.sum()/a.sum())/a.sum()
    raw, diff = [((8-np.arange(8))*p[:-1]+np.arange(1, 9)*p[1:])/8 for p in (x, dx)]
    d = 1/(z+q-u*(k[:-1]+.5))
    dd = -d*d*(dq-du*(k[:-1]+.5))
    v, dv, den, dden = 0., 0., 0j, 0j
    for i, j in combinations(range(8), 2):
        w = raw[i]*raw[j]*(j-i)**2
        dw = (raw[i]*diff[j]+raw[j]*diff[i])*(j-i)**2
        v += w
        dv += dw
        den += w*d[i]*d[j]
        dden += dw*d[i]*d[j]+w*(dd[i]*d[j]+d[i]*dd[j])
    a = v*(raw@d)/den
    da = (dv*(raw@d)+v*(diff@d+raw@dd)-a*dden)/den
    return a-(z+q-2.25*u), da-(dq-2.25*du)


class UniformVariations(unittest.TestCase):
    def test_atomic_includes_all_sectors_and_both_controls(self):
        for dq, du in ((1, 0), (0, 1), (1, -1)):
            for beta in (.36, .74):
                result = correction_derivative(I.of(beta), I.of(109, 110), I.of("58.16"), I.of(dq), I.of(du))
                for q in [109., 109.85, 110.]:
                    for omega in [0., .002, 3., 40., 800., 8100.]:
                        direct = direct_atomic(1j*omega, beta, q, 58.16, dq, du)
                        for box, val in zip(result, direct, strict=True):
                            for component, x in [(box.re, val.real), (box.im, val.imag)]:
                                self.assertLessEqual(component.a/SCALE-2.e-10, x)
                                self.assertLessEqual(x, component.b/SCALE+2.e-10)

    def test_response_truncated_and_full_against_direct_convolution(self):
        n, k = 14, 5
        a = [C(I.of(i+1), I.of(-i))/I.of((1+i)**2) for i in range(2*n)]
        b = [C(I.of(2*i+1), I.of(i))/I.of(2*(1+i)**2) for i in range(2*n)]
        u = [C(I.of(i+3), I.of(1-i))/I.of(2+i) for i in range(n)]
        lat = [(None, C(ONE, I.of(i)), C(I.of(-2), I.of(i+1))) for i in range(n)]

        def conj(z):
            return C(z.re, -z.im)

        def at(v, j):
            return v[j] if j >= 0 else conj(v[-j])

        for count in (n, n+3, 2*n):
            data = SimpleNamespace(size=n, thermal=dict(a=a[:count], b=b[:count], weiss=u), lat=lat, scale=2*ONE)
            for axis in (1, 2):
                occ, response = bath_response(data, k, axis)
                v = [w*w*d[axis] if i >= k else C(ZERO) for i, (w, d) in enumerate(zip(u, lat, strict=True))]
                self.assertEqual(occ, sum((2*value.re for value in v), ZERO))
                for j, box in enumerate(response):
                    expected = sum(((at(a, j-i)-b[j+i+1])*t+(a[j+i+1]-at(b, j-i))*conj(t)
                                    for i, t in enumerate(v)), C(ZERO))
                    for component, x in [(box.re, expected.re), (box.im, expected.im)]:
                        self.assertLessEqual(component.a, x.a)
                        self.assertLessEqual(x.b, component.b)
                        if count == 2*n:
                            # Two rounded products on the coarser 2^-50 grid.
                            # Each direction has l1 norm below 4*n and each
                            # coefficient below 3. Include both frequency signs.
                            self.assertLess((component.b-component.a)/SCALE, 64*n*n/UNIT)
        data.thermal["a"] = a[:n-1]
        with self.assertRaises(ValueError):
            bath_response(data, k, 1)


def identity_system():
    # A diagonal toy linearization with a single controlled direction.
    radii = [U]*6+[0, U]
    rows = []
    for i in range(6):
        a = [0]*8
        if i < 4:
            a[i] = U
        if i == 3:
            a[-1] = -U//4
        rows.append(dict(center=0, error=0, coefficients=a))
    data = dict(radii=radii, high_direction=2, diagnostics=dict(high=1),
                inverse=[[int(i == j)*INV for i in range(6)] for j in range(6)],
                equations=rows[:4], image=rows[4:], nbox=[SCALE//2]*2)
    _, data["bounds"] = validate("U", data, I(*data["nbox"]), radii, 2)
    return data


class WitnessReplay(unittest.TestCase):
    def test_independent_check_and_mutations(self):
        sample = identity_system()
        value, finite, high = direction_bounds(sample, "U")
        self.assertEqual(value, ONE/4)
        self.assertEqual(finite, .25)
        self.assertEqual(high, .5)
        for target, key, v in [
                (("diagnostics",), "high", 2),
                (("bounds", 3), "center", 4),
                (("equations", 2, "coefficients"), 6, 1),
                (("equations", 2), "error", U),
                (("inverse", 0), 0, 0),
                (("image", 0), "center", -1),
                (("radii",), 7, U-1)]:
            data = deepcopy(sample)
            obj = data
            for k in target:
                obj = obj[k]
            obj[key] = v
            with self.assertRaises(ArithmeticError):
                direction_bounds(data, "U")


if __name__ == "__main__":
    unittest.main()
