import unittest
from fractions import Fraction as Q
from math import floor

from cascade_science.exact_faces import FACES, HEIGHT, atomic_charge, certificate, free_c_charge


class ExactSignTest(unittest.TestCase):
    def test_all_intervals(self):
        f, c, lf, lc = certificate(512)
        self.assertEqual([s for _, s, _, _ in f], [1, -1]*5)
        self.assertEqual([s for _, s, _, _ in c], [-1, 1])
        self.assertGreater(min(r[-1] for r in f), Q(".0001"))
        self.assertTrue(lc > lf > 0)

    def test_reflection(self):
        for x in FACES:
            a = atomic_charge(x, HEIGHT)+atomic_charge(-x, -HEIGHT)
            b = free_c_charge(x)+free_c_charge(-x)
            for value in (a, b):
                self.assertLessEqual(value.a, 0)
                self.assertGreaterEqual(value.b, 0)

    def test_published_enclosures(self):
        f, c, _, _ = certificate(1024)
        self.assertEqual(floor(min(row[-1] for row in f)*10**12), 398633857)
        self.assertEqual(floor(min(row[-1] for row in c)*10**12), 24078210412)

    def test_wide_bath_not_certified(self):
        with self.assertRaises(ArithmeticError):
            certificate(32, link=Q("27"))
        with self.assertRaises(ValueError):
            certificate(512, gamma=-Q(1))
