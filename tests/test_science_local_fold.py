"""Analytic controls for local continuation and signed line integrals."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cascade_science.thf_reference import State

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]/"scripts"), *sys.path]):
    from science_ipt_local_fold import circulation, intersection, linearization, pack, shell, turns


class Parabola:
    """Exact fixed point set nu = .66 - (vf-.4)^2."""

    model = lattice = None
    grid = SimpleNamespace(size=1)

    @staticmethod
    def step(nu, state):
        delta = nu-.66+(state.vf-.4)**2
        new = State(state.vf+delta, 0., 0., np.array([(state.vf-.4)**2-1j]))
        row = dict(nu=nu, mu_c=0., mt=0., mu_f=state.vf, dvf=abs(delta), charge_error=0.,
                   ds=abs(new.sigma-state.sigma).max())
        return new, row


class PinnedParabola:
    def __init__(self, *args):
        self.anchor = None

    def step(self, nu, state):
        new, row = Parabola.step(nu, state)
        new.vf += self.anchor-state.vf
        return new, row


class LocalFoldTests(unittest.TestCase):
    @patch("science_ipt_local_fold.PinnedAtom", PinnedParabola)
    def test_singular_directions(self):
        state = State(.4, 0., 0., np.array([-1j]))
        _, row = Parabola.step(.66, state)
        row["mu"] = .4
        result, _ = linearization(Parabola(), row, state, .001, True)
        for key, value in dict(sigma_min=0., sigma_next=1., transverse=40., curvature=-2.,
                               rate=.025, pinned_min=1., R_a=0., R_nu=1., check=0.).items():
            self.assertAlmostEqual(result[key], value, places=6)

    def test_turn(self):
        points, rows = [], []
        for x in (-.035, .005, .045):
            state = State(.4+x, 0., 0., np.array([x*x-1j]))
            nu = .66-x*x
            points.append(pack(nu, state))
            rows.append(Parabola.step(nu, state)[1])
        for sign in (1, -1):
            results = list(turns(Parabola(), np.array(points[::sign]), rows[::sign]))
            self.assertEqual(len(results), 3)
            row, state = results[-1]
            self.assertAlmostEqual(row["nu"], .66, places=7)
            self.assertAlmostEqual(state.vf, .4, places=5)
            self.assertAlmostEqual(row["curvature"], -2., places=2)
            # Both roots lie beyond the largest sampled filling.
            target = .66-.003**2
            self.assertGreater(target, max(r["nu"] for r in rows))
            v = pack(row["nu"], state)
            left, _ = intersection(Parabola(), target, points[0], rows[0], v, row)
            right, _ = intersection(Parabola(), target, v, row, points[-1], rows[-1])
            self.assertAlmostEqual(left.vf, .397, places=5)
            self.assertAlmostEqual(right.vf, .403, places=5)

    def test_signed_circulation(self):
        data = [dict(nu=x, u=y, mu=x*x+3*y, X=2*x+y*y) for x, y in shell(8)]
        data.append(data[0])
        for sign in (1, -1):
            for stride in (1, 2, 4):
                horizontal, vertical = circulation(data[::sign], stride)
                self.assertAlmostEqual(horizontal, -sign*3*1.6)
                self.assertAlmostEqual(vertical, sign*2*1.6)
        with self.assertRaises(ValueError):
            circulation(data[:-1], 1)


if __name__ == "__main__":
    unittest.main()
