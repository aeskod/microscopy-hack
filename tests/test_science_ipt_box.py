import unittest
from decimal import Decimal, localcontext
from fractions import Fraction as Q

from cascade_science.ipt_box import (C, I, NODES, SCALE, certificate, example, exp_interval, quadrature,
                                    triples)


class ContinuumBoxTests(unittest.TestCase):
    def encloses(self, interval, x):
        a, b = interval.fractions()
        self.assertLessEqual(a, x)
        self.assertGreaterEqual(b, x)

    def test_outward_arithmetic(self):
        for a in [Q(-7, 3), Q(-1, 85), Q(4, 3), Q(70, 9)]:
            for b in [Q(-2, 9), Q(2, 11), Q(3, 7)]:
                x, y = I.of(a), I.of(b)
                self.encloses(x*y, a*b)
                self.encloses(x/y, a/b)
                self.encloses(x-y, a-b)
                z = C(x, y)
                self.encloses(z.inv().re, a/(a*a+b*b))
                self.encloses(z.inv().im, -b/(a*a+b*b))
        with self.assertRaises(ArithmeticError):
            I.of(-1, 1).inv()

    def test_exponential(self):
        with localcontext() as context:
            context.prec = 120
            for v in ("-2048", "-256", "-5", "0", ".91", "17.82", "2048"):
                self.encloses(exp_interval(I.of(v)), Q(Decimal(v).exp()))

    def test_interpolation_exact_polynomials(self):
        grid, error = quadrature(7)
        self.assertGreater(error, 0)
        self.assertLess(error, Q(1, 10**17))
        for j in range(len(NODES)):
            self.assertEqual(sum(w*k**j for k, w in grid), sum(i**j for i in range(128)))

    def test_weiss(self):
        data, (mt, _), _ = example()
        n, dn, rows = triples(data, I.of(mt))
        self.assertGreater(dn.a, 0)
        self.assertGreater(n.a*1000, 704*SCALE)
        self.assertLess(n.b*1000, 705*SCALE)
        self.encloses(sum(row[2] for row in rows), 1)
        self.encloses(sum(row[3] for row in rows), 0)

    def test_brouwer_physical_impossibility(self):
        for local in (False, True):
            cert = certificate(*example(local))
            self.assertTrue(cert["inside"] and cert["excluded"])
            self.assertLess(500*cert["margin"].b, -SCALE)
            for val in cert["image"]:
                self.assertLess(val.radius()*10**9, SCALE)

    def test_inadequate_tail_cannot_certify(self):
        q = certificate(*example(), levels=8)
        self.assertFalse(q["inside"])
        self.assertFalse(q["excluded"])


if __name__ == "__main__":
    unittest.main()
