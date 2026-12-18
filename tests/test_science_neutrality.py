"""Independent checks on the all-frequency PH proof and charge-current identity."""
import csv
from fractions import Fraction as Q
from pathlib import Path
import unittest

import numpy as np

from cascade_science.charge_current import compare, ph_bound
from cascade_science.hexagon_bounds import PI, variance
from cascade_science.ipt_box import I, ONE, SCALE, ZERO
from cascade_science.neutrality import (arc, atomic_upper, bath_bounds, certify, cutoff, d_upper,
                                        kinetic_lower, margin, mass_bound, material, radii, root)
from cascade_science.thf_reference import Lattice, Model
from cascade_science.two_site import ground_ipt, symmetric_auxiliary


with (Path(__file__).resolve().parents[1]/"examples/ipt_symmetry.csv").open() as f:
    FAMILIES = {r["family"]: r for r in csv.DictReader(f)}
CONTROL = FAMILIES["th1.06"]


class Neutrality(unittest.TestCase):
    def test_geometry(self):
        table = radii(0, 96)
        for power, moment in [(0, 1), (1, Q(5, 12)), (2, Q(7, 30))]:
            total = ZERO
            for _, x, w in table:
                value = w
                for _ in range(power):
                    value *= x
                total += value
            self.assertLessEqual(total.a, moment*SCALE)
            self.assertGreaterEqual(total.b, moment*SCALE)
        m = material(CONTROL, 0, parts=128)
        self.assertLess(m.mass.a, variance().a)
        self.assertGreater(m.mass.b, variance().b)
        a = arc(ONE/root(I.of(3)))-PI/6
        self.assertLessEqual(a.a, 0)
        self.assertGreaterEqual(a.b, 0)
        with self.assertRaises(ValueError):
            cutoff(I.of(5))

    def test_lattice_at_arbitrary_imaginary_arguments(self):
        for name in ("th1.00_w0.7", "th1.06", "th1.00_w0.9"):
            row = FAMILIES[name]
            p = Model(**{k: float(v) for k, v in row.items() if k != "family"})
            m = material(row, 6)
            lattice = Lattice.build(p, 6, reduce=False)
            self.assertLessEqual(m.mass.a/SCALE, lattice.variance)
            self.assertGreaterEqual(m.mass.b/SCALE, lattice.variance)
            w = np.array([.02, 1., 3.14, 10., 33., 160., 1024.])
            for gamma in (0., .37, 1.):
                for scale in (100., 0., 7000.):
                    f = w+scale/w
                    g = -lattice.direct(1j*f, 1j*(w+gamma))[0].imag
                    d = 1/g-f
                    dmax = np.array([d_upper(m, I.of(v), ONE).b/SCALE for v in w])
                    self.assertTrue(np.all((0 < d) & (d <= dmax)))

    def test_mass_cap_with_independent_fractions(self):
        mat = material(FAMILIES["th1.00_w0.7"], 6)
        g = bath_bounds(mat, I.of(".998", "1.002"), ONE, 96)
        u = I.of(30, 31)
        atom = atomic_upper(g.beta, u)
        x, moment = mass_bound(mat, g, u, atom)
        self.assertLess(x.b/SCALE, .68)
        c = Q(x.b, SCALE)
        # Re-evaluate min endpoint and scalar inequality without scaled division.
        lhs = c-Q(7, 4)
        for d, w, other in g.data:
            inv = min((w+moment/w).b, (other+atom/w).b)
            term = Q(d.b*inv, SCALE*SCALE)
            lhs += min(12*c*v/(Q(g.beta.b, SCALE)*(term+v*v*c)) for v in (30, 31))
        self.assertGreater(lhs, 0)
        b = kinetic_lower(mat, g, u, x)
        self.assertGreater(b.a/SCALE, 7.)
        self.assertGreater(margin(mat.mass, u, b, x, moment).a/SCALE, 200)
        self.assertLess(margin(mat.mass, u, b, x, 3*moment).a, 0)

    def test_kinetic_bound_against_direct_rational_sum(self):
        for name in ("th1.00_w0.9", "th1.06"):
            m = material(FAMILIES[name], 6)
            grid = bath_bounds(m, ONE, ONE, 64)
            u = I.of(58)
            cp = I.of(".43")
            lower = kinetic_lower(m, grid, u, cp).a/SCALE
            w = np.pi*(2*np.arange(20000)+1)
            upper = 0.
            for a, d, h in m.groups:
                k = d.a/a.b
                upper += (4*a.b/SCALE)*np.sum(1/((w+58**2*.43/w)*(w+1+k/w)+h.a/a.b))
            self.assertGreater(upper, lower)

    def test_product_bound_with_multiple_weiss_poles(self):
        for beta, u in ((.5, 4.), (1., 58.16), (2., 94.)):
            e = np.array([-38., -12., -1., 1., 12., 38.])
            p = np.array([.07, .08, .35, .35, .08, .07])
            h = symmetric_auxiliary(8, beta, u, e, p)
            energies, v = np.linalg.eigh(h)
            w = np.geomspace(.01, 1000., 60)
            k = (w[:, None]/(w[:, None]**2+energies**2))@(v[0]**2)
            x = w/np.sqrt(3)
            scale = (x[:, None]**2/(x[:, None]**2+e**2))@p
            atomic = atomic_upper(I.of(beta), I.of(u)).b/SCALE
            m2 = 3*(p@e**2)+6*(p@(e*np.tanh(beta*e/2)))**2
            self.assertTrue(np.all(k >= 1/(w/scale**3+atomic/w)-1.e-12))
            self.assertTrue(np.all(k >= w/(w*w+m2+atomic)-1.e-12))
            self.assertLessEqual(h[0]@h[0], m2+atomic+1.e-9)
            self.assertGreaterEqual(h[0]@h[0], m2-1.e-9)

    def test_ph_intervals_and_control_sign(self):
        mat = material(CONTROL, 6)
        result = certify(mat, bath_bounds(mat, I.of(".998", "1.002"), ONE, 96), I.of(55, 60))
        self.assertGreater(result["gap"].a/SCALE, 3000.)
        with self.assertRaises(ValueError):
            bath_bounds(mat, ZERO, ONE, 96)
        with self.assertRaises(ValueError):
            ph_bound(58, 1, .25, 1)

    def test_independent_spectral_and_commutator_traces(self):
        for mu, bath in ((0., 0.), (43., -3.), (-82., 7.)):
            result = compare(1., 58.16, mu, bath, 6.)
            self.assertLess(abs(result["residual"]), 1.e-8)
            if not mu:
                self.assertGreater(result["spectral"], result["lower"])
                self.assertGreater(result["ipt_lower"], 20*result["ipt"])
                self.assertLess(abs(result["kernel_error"]), 1.e-9)

    def test_zero_temperature_all_strengths(self):
        u = 1.
        for v in np.geomspace(1.e-4, 1.e3, 40):
            p = ground_ipt(8, u, v)
            b = -p.mixing*v/8
            self.assertGreater((b/v)**2, (p.mass-.25)*2/3)
            self.assertGreater(ph_bound(u, v, p.mass, b), 9*p.mass*v*v)


if __name__ == "__main__":
    unittest.main()
