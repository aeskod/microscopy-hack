"""Exact Gibbs states, nontrivial signs and independently computed rational pivots."""
from fractions import Fraction as Q
import unittest

import numpy as np

from cascade_science.charge_current import centered, compare, thermal_operators
from cascade_science.charge_moments import C, Entry, PI, certify, statistics
from cascade_science.current_limits import best_residual, fourth_charge, residual, reverse_pivots, upper_second
from cascade_science.current_projection import Problem, estimate, form, gap, setup
from cascade_science.exact_impurity import solve
from cascade_science.ipt_box import I, ONE, SCALE
from cascade_science.ipt_reference import Matsubara
from cascade_science.two_site import auxiliary, finite_ipt


class CurrentLimits(unittest.TestCase):
    def test_upper_hull(self):
        for k in range(-4, 5):
            exact = tuple(I.of(k**j) for j in (1, 2, 3))
            self.assertEqual(fourth_charge(exact).b, SCALE*k**4)
        for k in range(-3, 3):
            values = [-4, k, k+1, 4]
            exact = tuple(I.of(Q(sum(x**j for x in values), 4)) for j in (1, 2, 3))
            self.assertEqual(fourth_charge(exact).b, SCALE*sum(x**4 for x in values)//4)

    def test_second_moment_from_two_fock_traces(self):
        cases = [(1., 58.16, 0., 0., 6.), (.5, 33., 48., -14., 9.),
                 (.1, 67., -13., 15., -19.), (.4, 55., -92., -2., 8.), (.9, 6., 4., 0., 0.)]
        for args in cases:
            _, u, mu, _, v = args
            shell, (tt, yy, t, wt, zzt) = thermal_operators(*args)
            data = compare(*args)
            n = data["n"]
            moments = [shell@((np.arange(9)-4)**j) for j in (1, 2, 3)]
            self.assertLessEqual(t, 1.e-12)
            self.assertLessEqual(yy, tt+1.e-10)
            self.assertLessEqual(tt+yy, 4*v*v*(20-moments[1])+1.e-9)
            self.assertGreaterEqual(t*zzt, wt*wt-1.e-10)

            def box(x):
                return I.of(float(x)-1.e-11, float(x)+1.e-11)
            p = Problem(box(n), box(mu), box(u), I.of(v*v), box(data["c"]),
                        tuple(map(box, (t, wt, *moments))), [])
            for chain in (False, True):
                cap = upper_second(p, box(centered(shell, n, 3)), chain=chain)
                self.assertLessEqual(data["spectral"], cap.b/SCALE+1.e-7)

    def test_one_pole_saturates_cauchy_for_every_product(self):
        for x in [-130, -4, 0, 12, 20003]:
            data = []
            for j in (0, 5, 49):
                w = (2*j+1)*PI
                z = C(I.of(-x), -w)/(x*x+w*w)
                data.append(Entry(j, w, z, z, z))
            p = Problem(ONE/2, ONE, ONE, ONE, ONE, (), data)
            for group in [(1,), (0, 2), (0, 1, 2)]:
                margin = residual(p, I.of(x*x), I.of(x), group)
                self.assertLessEqual(margin.a, 0)
                self.assertGreaterEqual(margin.b, 0)
            with self.assertRaises(ValueError):
                residual(p, I.of(1), ONE, (0, 0))

    def test_no_false_exclusion_on_exact_greens_functions(self):
        for args in [(1., 58.16, 0., 0., 6.), (.54, 40., 25., -12., 10.),
                     (.82, 48., -100., -19., 6.)]:
            beta, u, mf, _, v = args
            z = Matsubara(beta, 512).z
            exact = solve(8, *args)
            data = statistics(exact.green(z), exact.sigma(z))
            r = certify(data, beta, u, "1e-8", "1e-4", mu_f=mf, variance=v*v)
            p = setup(dict(data=data, beta=beta, u=u, mf=mf, cap=v*v), ("1e-8", "1e-4", ".01"))
            cap = upper_second(p, r["skew"], chain=True)
            self.assertLessEqual(best_residual(p, cap, r["required"])[0], 0)
            for alpha in (1, 6, 8):
                a = estimate(p, 1, alpha=alpha)
                b = reverse_pivots(p, 1, a, alpha=alpha)
                self.assertLessEqual(min(b), 0)
                d, off, _ = form(p, 1, a, alpha=alpha)
                self.assertLessEqual(gap(d, off), 0)

    def test_independent_back_substitution(self):
        beta, u, v = 1., 58.16, 6.
        z = Matsubara(beta, 512).z
        h = auxiliary(8, beta, u, v)
        levels, vec = np.linalg.eigh(h)
        s = finite_ipt(8, beta, u, v).mass*((1/(z[:, None]-levels))@vec[0]**2)
        data = statistics(1/(z-v*v/z-s), s)
        p = setup(dict(data=data, beta=beta, u=u, mf=0., cap=v*v), ("1e-8", "1e-4", ".01"))
        for alpha in (1, 4, 8):
            a = estimate(p, 1, alpha=alpha)
            d, off, _ = form(p, 1, a, alpha=alpha)
            bound = Q(gap(d, off), SCALE)
            self.assertGreater(bound, 0)
            self.assertGreater(min(reverse_pivots(p, 1, a, bound-Q(1, 10**6), alpha=alpha)), 0)
            self.assertLessEqual(min(reverse_pivots(p, 1, a, bound+Q(1, 10**5), alpha=alpha)), 0)
            self.assertLessEqual(min(reverse_pivots(p, 1, [0]*13, alpha=alpha)), 0)
        for alpha in (-1, 0, 0.5, 300):
            with self.assertRaises(ValueError):
                form(p, 1, a, alpha=alpha)
            with self.assertRaises(ValueError):
                reverse_pivots(p, 1, a, alpha=alpha)


if __name__ == "__main__":
    unittest.main()
