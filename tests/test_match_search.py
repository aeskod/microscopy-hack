from types import SimpleNamespace
import unittest

from cascade_hunters.baseline import prep
import numpy as np

from cascade_matcher import Matcher
from cascade_matcher.physical import _best_paths, _gate_hypotheses, filling_at_gate


class SearchTests(unittest.TestCase):
    def test_fast_affine_matches_direct_pearson_search(self):
        rng = np.random.default_rng(32)
        bias = np.linspace(-75, 74.6, 188)
        gate = np.arange(-34., 37., 4.)
        didv = rng.lognormal(size=(len(bias), len(gate)))
        prepared = prep(didv, bias)
        templates = {
            name: prep(rng.lognormal(size=(len(bias), 161)), bias)
            for name in ("candidate-a", "candidate-b")
        }
        baseline = SimpleNamespace(bias=bias, cand=templates, index=[
            dict(name=name, theta=1.0, eps=7.0, w0w1=.8) for name in templates
        ])
        ranks = Matcher(baseline).rank(dict(didv=didv, bias=bias, gate=gate))
        self.assertEqual(len(ranks), 2)
        for candidate in ranks:
            oracle = []
            for offset in np.linspace(-1.5, 1.5, 13):
                for scale in np.linspace(.92, 1.08, 17):
                    columns = np.rint(((gate - offset) / (9.5 * scale) + 4) / .05)
                    template = templates[candidate.name][:, np.clip(columns.astype(int), 0, 160)]
                    oracle.append((np.corrcoef(prepared.ravel(), template.ravel())[0, 1], offset, scale))
            best = max(score for score, _, _ in oracle)
            self.assertAlmostEqual(candidate.score, best)
            calibration = (candidate.calibration.gate_offset, candidate.calibration.gate_scale)
            chosen = next(score for score, offset, scale in oracle if (offset, scale) == calibration)
            self.assertAlmostEqual(chosen, best)

    def test_quadratic_inverse_and_gate_clipping(self):
        filling = np.linspace(-4, 4, 81)
        for curvature in (-.13, 0., .13):
            gate = .9 + 9.5 * 1.065 * filling + curvature * filling**2
            np.testing.assert_allclose(filling_at_gate(gate, .9, 1.065, curvature), filling, atol=1e-12)
        voltage = np.arange(-35., 38.)
        _, proposed = _gate_hypotheses(voltage, 3.9, True)
        self.assertTrue(np.all(proposed >= -3.9 - 1e-12))
        self.assertTrue(np.all(proposed <= 3.9 + 1e-12))

    def test_fused_paths_match_direct_search(self):
        rng = np.random.default_rng(64)
        dots = rng.normal(size=(4, 8, 12, 5)).astype(np.float32)
        power = rng.uniform(.1, 3, size=(4, 12, 5)).astype(np.float32)
        maps = np.array([2, 0, 3])
        nu = rng.integers(12, size=(3, 5, 8))
        shifts = rng.integers(5, size=(3, 5, 8)).astype(np.int16)
        scores, gates, energies = _best_paths(dots, power, 3., maps, nu, shifts)
        for row, index in enumerate(maps):
            variants = {}
            for energy in range(shifts.shape[0]):
                for gate in range(shifts.shape[1]):
                    columns = nu[row, gate]
                    picks = shifts[energy, gate]
                    dot = np.sum(dots[index, np.arange(8), columns, picks], dtype=float)
                    norm = np.sqrt(np.sum(power[index, columns, picks], dtype=float))
                    variants[energy, gate] = dot / (3 * norm + 1e-12)
            energy, gate = max(variants, key=variants.get)
            self.assertEqual((energies[row], gates[row]), (energy, gate))
            self.assertAlmostEqual(scores[row], variants[energy, gate])


if __name__ == "__main__":
    unittest.main()
