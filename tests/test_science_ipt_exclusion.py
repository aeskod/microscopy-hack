import unittest
from dataclasses import replace
from fractions import Fraction as Q

import numpy as np

from cascade_science.ipt_box import C, I, SCALE, ZERO, example, triples
from cascade_science.ipt_exclusion import (Slab, atom_union, exclusion, global_range, grid, mass_range,
                                          shifted_atom, square)
from cascade_science.ipt_reference import moment, pair_min
from cascade_science.two_pole import Bath, Problem


class ExclusionTests(unittest.TestCase):
    def test_first_moment_demands_all_four_inequalities(self):
        for simple in (False, True):
            for local in (False, True):
                d, _, _ = example(local, simple)
                domain = global_range(d)
                self.assertGreater(min(domain[k].a for k in ("left", "right", "below", "above")), 0)
                with self.assertRaises(ArithmeticError):
                    global_range(d, lo=Q(7, 10))
                with self.assertRaises(ArithmeticError):
                    global_range(d, mlo=Q(0))
                with self.assertRaises(ValueError):
                    global_range(replace(d, coupling=(Q(20), Q(1))))

    def test_integer_envelope_at_interior_kinks(self):
        low, high = mass_range(I.of(".60", ".78")).fractions()
        self.assertEqual(low, Q(3, 16))
        self.assertGreaterEqual(high, Q(7*6*4, 100))
        for n in np.linspace(.6, .78, 101):
            x = moment(n, pair_min(n), 1.)
            self.assertGreaterEqual(x, float(low)-2.e-14)
        self.assertEqual(square(I.of(-2, 1)).fractions(), (0, 4))

    def test_independent_thermal_matrix_within_tail_bounds(self):
        for shift in [15, 0]:
            data, _, _ = example(local=not shift, simple=True)
            p = Problem(8, 1., 58.16, 94., Bath(np.array([-24., 21.]), np.array([100., 144.])), shift)
            for m in ["-1.3", "-0.15", ".68"]:
                n = float(triples(data, I.of(m))[0].fractions()[0])
                slab = Slab(data, I.of(m), global_range(data)["n"], 48)
                last = np.inf
                for x in [".19", ".28", ".44", "1.1"]:
                    q = p.update(n, float(x))
                    self.assertLess(q.residual[1], last)
                    last = q.residual[1]
                    for val, bounds in zip(q.residual, [slab.charge(I.of(x)), slab.mass(I.of(x))], strict=True):
                        a, b = map(float, bounds.fractions())
                        self.assertLessEqual(a, val)
                        self.assertGreaterEqual(b, val)

    def test_local_unphysical_root_not_in_admissible_set(self):
        for local in (True, False):
            d, (m, x), _ = example(local, True)
            slab = Slab(d, I.of(m), global_range(d)["n"], 64)
            self.assertGreater(mass_range(slab.n).a, I.of(x).b)
            for interval in (slab.charge(I.of(x)), slab.mass(I.of(x))):
                self.assertLess(interval.a, 0)
                self.assertGreater(interval.b, 0)
            cells = slab.exclude()
            self.assertEqual(len(cells), 1)
            self.assertEqual(cells[0][2], "mass_upper")
            self.assertLess(cells[0][3].b, 0)

    def test_undecided_is_not_exclusion(self):
        data, _, _ = example()
        _, rows, ok = exclusion(data, count=1, max_depth=0)
        self.assertFalse(ok)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["reason"], "undecided")
        self.assertEqual(rows[0]["mt"], I(-2*SCALE, 3*SCALE))

    def test_complete_rounded_cover(self):
        data, _, _ = example(local=False, simple=True)
        _, leaves, ok = exclusion(data)
        self.assertTrue(ok)
        self.assertLessEqual(max(row["depth"] for row in leaves), 10)
        methods = {c[2] for r in leaves for c in r["cells"]}
        self.assertTrue({"charge", "mass_upper"} <= methods)
        self.assertEqual({r["reason"] for r in leaves}, {"outside", "covered"})

    def test_shift_family_contains_direct_atomic_resolvents(self):
        d, _, _ = example(local=True)
        family = replace(d, shift=I.of(0, 16))
        for shift in ["0", ".43", "3.7", "15.07406409048", "16"]:
            s = I.of(shift)
            ref = grid(replace(d, shift=s), 8)[0]
            for w, atom, _ in ref[::3]:
                z = C(ZERO, w)
                enclosed = atom_union(family, z)
                direct = shifted_atom(family, z, s)
                for k, v, box in [(direct.re, atom.re, enclosed.re), (direct.im, atom.im, enclosed.im)]:
                    self.assertLessEqual(k.a, v.b)
                    self.assertGreaterEqual(k.b, v.a)
                    self.assertLessEqual(box.a, v.a)
                    self.assertGreaterEqual(box.b, v.b)


if __name__ == "__main__":
    unittest.main()
