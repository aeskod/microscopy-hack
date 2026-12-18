"""Operator checks with all projectors and arbitrary shell combinations."""
from math import comb
import unittest

import numpy as np

from cascade_science.charge_moments import statistics
from cascade_science.charge_trace import _basis
from cascade_science.current_projection import (H, P, R, Z, conditional, form, gap, positive,
                                               search, setup)
from cascade_science.exact_impurity import solve
from cascade_science.ipt_box import I, ONE, SCALE
from cascade_science.ipt_reference import Matsubara
from cascade_science.two_site import auxiliary, finite_ipt


def exact_gram(beta, u, mu, bath, v):
    """8 × 8 Gram matrices in the projected transition basis from explicit eigenvectors."""
    blocks = []
    for k in range(8):
        for two in range(8-k):
            sectors = _basis(k, two, u, mu, bath, v)
            blocks.append((comb(7, k)*comb(7-k, two), sectors))
    minimum = min(b[0][0] for _, bs in blocks for b in bs)
    shells, edge = np.zeros(9), np.zeros(8)
    gram = np.zeros((3, 8, 8))
    compressed = np.zeros((8, 8))
    omega = 51.
    for count, blocks in blocks:
        prob = [count*np.exp(-beta*(s[0]-minimum)) for s in blocks]
        for (_, vec, m), weight in zip(blocks, prob, strict=True):
            shells += np.bincount(m, (vec*vec)@weight, minlength=9)
        spectators = blocks[0][2]
        b, f = np.split(blocks[1][1], 2)
        edge += np.bincount(spectators, 2*v*(b*f)@prob[1], minlength=8)
        for j, (left, right) in enumerate(((f, blocks[0][1]), (blocks[2][1], b))):
            lines = np.array([(left.T@((spectators[:, None] == i)*right)).ravel()
                              for i in range(8)])
            d = (blocks[j+1][0][:, None]-blocks[j][0]).ravel()
            wt = (prob[j+1][:, None]+prob[j]).ravel()
            for power in range(3):
                gram[power] += (lines*(wt*d**power))@lines.T
            compressed += (lines*(wt*d**2/(1+(d/omega)**2)))@lines.T
    total = sum(shells)
    return shells/total, edge/total, gram/total, compressed/total, omega


class CurrentProjection(unittest.TestCase):
    def test_operator_gram_from_lehmann_lines(self):
        rng = np.random.default_rng(927)
        for args in ((1., 58.16, 0., 0., 6.), (.6, 55., 28., -8., 12.), (1., 43., -69., 1., 3.)):
            beta, u, mu, bath, v = args
            shell, edge, (g, l, ll), filtered, w = exact_gram(*args)
            n = np.arange(9)@shell/8
            x = np.arange(8)-7*n
            bare = u*Z-mu
            probs, smaller = shell@P, shell@R
            np.testing.assert_allclose(g, np.diag(probs), atol=1.e-12)
            np.testing.assert_allclose(l@x, probs*x*bare+.5*H.T@edge, atol=1.e-11)
            bound = v*np.sqrt((8-np.arange(8))*(1+np.arange(8))*shell[1:]*shell[:-1])/4
            self.assertTrue(np.all(abs(edge) <= bound+1.e-12))
            exact = x@filtered@x
            for a in np.r_[np.eye(8), np.ones((1, 8)), rng.normal(size=(32, 8))*4]:
                self.assertLessEqual(2*x@l@a-a@g@a-a@ll@a/w**2, exact+1.e-10)
                upper = np.sqrt(probs@((bare**2+v*v)*a**2))+7*v*np.sqrt(smaller@np.diff(a)**2)
                self.assertLessEqual(a@ll@a, upper**2+1.e-9)
            optimum = np.linalg.solve(g+ll/w**2, l@x)
            self.assertLessEqual(x@l@optimum, exact+1.e-9)

    def test_combinatorics(self):
        for k, mat in ((7, P), (6, R)):
            for row in range(9):
                for col in range(k+1):
                    a = [I.of(int(j == col)) for j in range(k+1)]
                    b = conditional(a, k, row)
                    self.assertAlmostEqual(b.a/SCALE, mat[row, col], places=14)
        np.testing.assert_allclose(H@Z, 2*Z)
        np.testing.assert_allclose(H@np.ones(8), 0)

    def test_strict_sign_and_resolution(self):
        z = [I.of(0)]*8
        self.assertFalse(positive([I.of(0)]+[ONE]*8, z))
        self.assertTrue(positive([ONE]*9, z))
        rng = np.random.default_rng(712)
        for _ in range(20):
            d = rng.integers(-5, 6, 9).astype(float)
            s = rng.integers(0, 16, 8).astype(float)
            dd = list(map(I.of, d))
            ss = list(map(I.of, s))
            exact = np.linalg.eigvalsh(np.diag(d)+np.diag(s**.5, 1)+np.diag(s**.5, -1))[0]
            approx = gap(dd, ss)/SCALE
            self.assertLessEqual(approx, exact+1.e-12)
            self.assertLessEqual(exact-approx, 1.0001e-6)
            self.assertEqual(positive(dd, ss), exact > 1.e-10)
        with self.assertRaises(ValueError):
            positive([ONE]*9, [-ONE]+z[1:])

    def test_exact_control_not_excluded_but_ipt_is(self):
        beta, u, mu, v = 1., 58.16, 0., 6.
        z = Matsubara(beta, 512).z
        ref = solve(8, beta, u, mu, 0., v)
        x = finite_ipt(8, beta, u, v).mass
        e, vec = np.linalg.eigh(auxiliary(8, beta, u, v))
        si = x*((1/(z[:, None]-e))@vec[0]**2)
        for truth, g, s in [(True, ref.green(z), ref.sigma(z)), (False, 1/(z-v*v/z-si), si)]:
            w = dict(beta=beta, mf=mu, u=u, cap=v*v, data=statistics(g, s))
            p = setup(w, ("1e-8", "1e-5", ".01"))
            best, idx, trial, _ = search(p, (1, 0, 2))
            d, s2, _ = form(p, idx, trial)
            self.assertEqual(best, gap(d, s2))
            self.assertEqual(positive(d, s2), not truth)
            if truth:
                self.assertLess(best, 0)
            else:
                self.assertGreater(best, 100*SCALE)
            with self.assertRaises(ValueError):
                form(p, idx, trial[:-1])


if __name__ == "__main__":
    unittest.main()
