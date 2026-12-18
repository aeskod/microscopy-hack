"""Controls for the atom, equations and the degree certificate at a charge facet."""
from fractions import Fraction as Q
from itertools import product
from math import comb
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from cascade_science.affine_disks import A, U, scalar
from cascade_science.coupled_bounds import LOCAL_U
from cascade_science.eta_bounds import atomic_terms, parameters
from cascade_science.ipt_box import C, I, ZERO
from cascade_science.spline_integral import SplineGrid
from cascade_science.thf_reference import Lattice, Model, Problem, State

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]/"scripts"), *sys.path]):
    from science_ipt_eta_axis import AtomicAxis
    from science_ipt_eta_degree import expand, verify_sign


def atomic_value(mu, w):
    """Exact atomic inverse for beta=ln 2, U=58; no recursion or minors."""
    weights = [comb(8, j)*Q(2)**(mu*(j-4)-29*(j-4)**2) for j in range(9)]
    p = [((8-i)*weights[i]+(i+1)*weights[i+1])/(8*sum(weights)) for i in range(8)]
    e = [58*i-203-mu for i in range(8)]
    mean = sum(x*y for x, y in zip(p, e, strict=True))
    var = sum(x*(y-mean)**2 for x, y in zip(p, e, strict=True))
    re = -sum(x*y/(w*w+y*y) for x, y in zip(p, e, strict=True))
    im = -sum(x*w/(w*w+y*y) for x, y in zip(p, e, strict=True))
    d = re*re+im*im
    r, t = -mean-re/d, w+im/d
    return var*r/(r*r+t*t), -var*t/(r*r+t*t)


class EtaBoundsTests(unittest.TestCase):
    def test_schur_enclosure_in_rationals(self):
        # ln 2 = 2 atanh(1/3); enclose the positive tail by a geometric sum.
        partial = 2*sum(Q(1, (2*j+1)*3**(2*j+1)) for j in range(84))
        beta = I.of(partial, partial+Q(3, 3**169))
        grid = SimpleNamespace(beta=beta, interaction=I.of(58),
                               z=[C(ZERO, I.of(y)) for y in (3, 91, 8501)])
        for mu, radius in product([88, 89, 90], [0, U//(2**15)]):
            eta = A.var([radius], 0, I.of(".125"))
            terms = atomic_terms(grid, scalar(mu), scalar(13), scalar(Q(5, 6)), eta)
            for val, y in zip(terms, [3, 91, 8501], strict=True):
                for d in [-1, 0, 1]:
                    w = y+Q(1, 8)+d*Q(radius, U)
                    re, im = atomic_value(mu, w)
                    a, b = val.d[0]
                    er = U*(re-13-Q(5, 6))-val.x-a*d
                    ei = U*(im-w)-val.y-b*d
                    self.assertLessEqual(er**2+ei**2, val.err**2)

    def test_facet_substitution_and_constraints(self):
        g = SimpleNamespace(n=I.of(".69117"), x=I.of(".401"), m=I.of(".85"), c=I.of("2.51"),
                            interaction=LOCAL_U, filling=I.of("1.8"))
        radii = expand([".000001", ".00003", ".0003", ".0001", ".0001"], 2)
        inputs, gap = parameters(g, radii, "root", I.of(".169"))
        self.assertEqual(gap, ZERO)
        self.assertEqual(inputs[2].d[2], (0, 0))
        self.assertNotEqual(inputs[8].d[2], (0, 0))
        data = dict(gap=gap, eta=inputs[8].real_interval(), phi=I.of("-.011"))
        self.assertTrue(verify_sign("root", data))
        self.assertFalse(verify_sign("hi", data))
        self.assertFalse(verify_sign("root", dict(data, phi=I.of(-1, 0))))
        with self.assertRaises(ArithmeticError):
            parameters(g, radii, "root", I.of(".25"))
        with self.assertRaises(ArithmeticError):
            parameters(g, radii, "lo", I.of("-.01"))

    def test_axis_does_not_move_the_weiss_input(self):
        p = Model()
        lat = Lattice.build(p, 6)
        q = AtomicAxis(p, lat, 1., 256)
        a = Problem(p, lat, 1., 256)
        a.grid = SplineGrid(1., 256)
        st = State(1.53, 2., .8, np.zeros_like(q.grid.z))
        original, row = a.step(1.8, st)
        flat, baseline = q.step(1.8, st)
        np.testing.assert_allclose(original.sigma, flat.sigma, rtol=1.e-8, atol=5.e-8)
        q.eta = .25
        changed, result = q.step(1.8, st)
        for key in ("nf", "mu", "pair", "moment", "margin"):
            self.assertEqual(baseline[key], result[key])
            self.assertAlmostEqual(baseline[key], row[key], delta=5.e-7)
        self.assertGreater(abs(flat.sigma-changed.sigma).max(), 1.e-6)


if __name__ == "__main__":
    unittest.main()
