"""Rational and direct numerical controls on positive spatial quadrature."""
from fractions import Fraction as Q
import unittest

import numpy as np

from cascade_science.hexagon_rules import OUTER, RULES, axial, boundary, end_corrections, lattice, line, points, sums
from cascade_science.radial import Hexagon
from cascade_science.thf_reference import Model, mesh


class HexagonRules(unittest.TestCase):
    def test_endpoint_rules_are_exact(self):
        for order in (4, 6, 8):
            for n in (6, 7, 8, 9, 10, 11, 12, 21):
                w = line(n, order)
                self.assertEqual(w, w[::-1])
                self.assertGreater(min(w), 0)
                for d in range(order):
                    self.assertEqual(sum(p*Q(j, n)**d for j, p in enumerate(w)), Q(1, d+1))
        with self.assertRaises(ValueError):
            line(5, 8)

    def test_original_and_midpoint(self):
        p = Model()
        for length in (6, 12, 16, 48):
            i, j, w = axial(length)
            k, wt = mesh(p, length)
            np.testing.assert_allclose(w[:, 0], wt, rtol=3.e-15, atol=0.)
            np.testing.assert_allclose(points(p, i, j, length), k, atol=2.e-17)
            self.assertEqual(np.count_nonzero(w[:, 1]), len(k)-len(mesh(p, length//2)[1]))
            self.assertTrue(np.all(w >= 0))
            np.testing.assert_allclose(w.sum(axis=0), 1., atol=1.e-13, rtol=0.)
            rho = (i*i+i*j+j*j)/length**2
            avg = rho@w
            self.assertAlmostEqual(avg[0], 5/12+1/(4*length**2), places=13)
            np.testing.assert_allclose(avg[1:], 5/12, atol=1.e-13, rtol=0.)
            np.testing.assert_allclose((rho**2)@w[:, 3:], 7/30, atol=1.e-13, rtol=0.)
            a = points(p, i, j, length)**3
            np.testing.assert_allclose(a@w, 0., atol=1.e-16)
        with self.assertRaises(ValueError):
            axial(9)

    def test_spectral_representation(self):
        f = np.array([1+.25j, -30+5j, 2+1j, -220+72j])
        c = np.array([2+1j, -8+3j, 150+1j, 60+26j])
        for p in [Model(), Model(m=0), Model(gamma=0), Model(prime=0)]:
            values = sums(p, 12, f, c, RULES+OUTER)
            for i, name in enumerate(RULES+OUTER):
                lat = lattice(p, 12, name)
                np.testing.assert_allclose(values[:, i], np.column_stack(lat.direct(f, c)),
                                           rtol=3.e-12, atol=5.e-15)
            base = sums(p, 6, f, c)[:, 0]
            np.testing.assert_allclose(values[:, 1], (4*values[:, 0]-base)/3, atol=5.e-15)
        with self.assertRaises(ValueError):
            sums(Model(), 12, f.conj(), c)

    def test_overlapping_outer_stencils_exactly(self):
        for order in (4, 6, 8):
            m = order-2
            d = dict(enumerate(end_corrections(order)))
            d[0] -= Q(1, 2)
            with self.assertRaises(ValueError):
                axial(m-1, (f"outer{order}",))
            for n in range(m, 2*m+2):
                i, j, w = axial(n, (f"outer{order}",))
                exact, r = [], []
                for x, y in zip(i.tolist(), j.tolist(), strict=True):
                    t = [d.get(n-z, 0) for z in (x, x+y, y, -x, -x-y, -y)]
                    a = 1+sum(t)+sum(t[k-1]*t[k] for k in range(6))
                    exact.append(Q(a)/(3*n*n))
                    r.append(Q(x*x+x*y+y*y, n*n))
                self.assertGreater(min(exact), 0)
                self.assertEqual(sum(exact), 1)
                np.testing.assert_allclose(w[:, 0], list(map(float, exact)), rtol=2.e-14, atol=0.)
                m2 = sum(a*b for a, b in zip(exact, r, strict=True))
                m4 = sum(a*b*b for a, b in zip(exact, r, strict=True))
                self.assertEqual(m2-Q(5, 12), -Q(19, 72*n**4) if order == 4 else 0)
                if order >= 6:
                    self.assertEqual(m4-Q(7, 30), -Q(863, 360*n**6) if order == 6 else 0)

    def test_outer_weights_leave_interior_unchanged(self):
        i, j, w = axial(30, ("vertices",)+OUTER)
        core = np.maximum.reduce([abs(i), abs(j), abs(i+j)]) < 24
        self.assertTrue(np.all(w[core] == w[core, :1]))
        self.assertFalse(np.all(w[~core] == w[~core, :1]))

    def test_normal_derivative_controls_the_leading_term(self):
        p = Model()
        f = np.array([60j, 200+120j, 150j])
        c = np.array([30j, 121+110j, 140j])
        target = np.column_stack(Hexagon(p, 160, False).green(f, c))
        k = boundary(p, f, c)
        errors = []
        for n in [24, 48, 96, 192]:
            y = sums(p, n, f, c)
            errors.append(np.max(abs(y-target[:, None]), axis=(0, 2)))
        ratio = np.array(errors[:-1])/np.array(errors[1:])
        self.assertTrue(np.all((3.9 < ratio[:, 0]) & (ratio[:, 0] < 4.1)))
        self.assertTrue(np.all(abs(ratio[:, 1]-16) < .01))
        # The fourth-order endpoint stencil has appreciable preasymptotic terms.
        self.assertTrue(np.all(np.diff(abs(ratio[:, 2]-16)) < 0))
        self.assertLess(abs(ratio[-1, 2]-16), 1.)
        self.assertLess(np.max(abs((y[:, 0]-target)*n*n-k))/np.max(abs(k)), .0005)
        self.assertLess(errors[-1][-1], 1.e-12)


if __name__ == "__main__":
    unittest.main()
