from fractions import Fraction as Q
import unittest

from cascade_science.fermi_mixture import Trace, _fermi, logistic, polynomial, positive, propose
from cascade_science.ipt_box import I, SCALE, exp_interval


class TestFermiMixture(unittest.TestCase):
    def test_subdivision(self):
        self.assertGreater(positive([1, -1, 1]), 1)
        self.assertGreater(positive([0, 3 << 1900, -(2 << 950), 1]), 1)
        for p in ([1, -3, 1], [0, 1, -2, 1], [-1, 2], [1, -1], [0]):
            self.assertEqual(positive(p), 0)

    def test_rational_polynomial(self):
        a, c, b = [1, 5, 5, 17], [3, 0, -6, 2], Q(17, 9)
        p = polynomial(a, c, b)
        for x in map(Q, ("0", "3/7", "7", "1e15")):
            poly = sum(v*x**i for i, v in enumerate(p))/b.denominator
            exact = b-sum(v*k/(k+x) for v, k in zip(c, a, strict=True))
            for k in a:
                poly /= x+k
            self.assertEqual(poly, exact)

    def test_wide_energy(self):
        for x, y in ((1500, 1499), (501, 987), (155, 0), (304, 304)):
            a = _fermi(exp_interval(I.of(x)), exp_interval(I.of(y)))
            b = logistic(Q(x-y))
            self.assertLessEqual(max(a.a, b.a), min(a.b, b.b))
            self.assertLess(a.b-a.a, SCALE >> 110)

    def test_steep_charge_vs_temperature(self):
        for mass in (None, 8):
            tr = Trace(Q(1), (Q(-1), Q(0), Q(1)), (Q(-1, 10), Q(0), Q(10)), mass)
            bad = propose(tr, Q(1, 1000))
            self.assertEqual(bad["case"], "dual")
            self.assertGreater(tr.dual(Q(1, 1000), bad["coefficients"]), 0)
            self.assertEqual(tr.dual(Q(100), bad["coefficients"]), 0)
            self.assertFalse(tr.dual(Q(0), [0]*3))
            self.assertEqual(propose(tr, Q(2))["case"], "primal")

    def test_atom(self):
        tr = Trace(Q(1), (Q(-2), Q(0), Q(2)), (Q("-1.09861229"), Q(0), Q("1.09861229")))
        self.assertTrue(tr.primal(Q("1e-7"), [Q(0)], [Q(8)], Q(4)))
        self.assertFalse(tr.primal(Q("1e-10"), [Q(0)], [Q(8)], Q(4)))
        self.assertFalse(tr.primal(Q(1), [Q(0)], [Q(9)], Q(4)))
        self.assertEqual(tr.steepness(), 0)
        self.assertEqual(Trace(tr.t, tr.nu, tr.mu[::-1]).steepness(), tr.mu[-1])

    def test_invalid_trace(self):
        with self.assertRaises(ValueError):
            Trace(Q(1), (Q(0), Q(4)), (Q(0), Q(1)))
        with self.assertRaises(ValueError):
            Trace(Q(1), (Q(1), Q(0)), (Q(0), Q(1)))
