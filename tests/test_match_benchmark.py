"""Check reproducible synthetic sampling and the ranking metrics."""

from dataclasses import dataclass
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from src.cascade_matcher import benchmark as bench


@dataclass(frozen=True)
class Calibration:
    gate_offset: float = 0.0


def _candidate(name, score):
    return SimpleNamespace(name=name, score=score, calibration=Calibration())


def _row(name, theta, eps, w0w1):
    return dict(name=name, theta=theta, eps=eps, w0w1=w0w1)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.labels = dict(A=_row("A", 1.00, 2.0, 0.8), B=_row("B", 1.02, 3.0, 0.8),
                           C=_row("C", 1.06, 4.0, 0.9))
        self.baseline = SimpleNamespace(cand=dict.fromkeys(("C", "A", "B")), index=list(self.labels.values()))

    def test_synthetic_replay_preserves_draw_order_and_float32_round_trip(self):
        expected = []
        rng = np.random.default_rng(bench.REPLAY_SEED)
        for level, scale in bench.LEVELS.items():
            for profile in bench.PROFILES:
                for _ in range(2):
                    name = str(rng.choice(list(self.baseline.cand)))
                    local = np.random.default_rng(rng.integers(2**31))
                    expected.append((level, scale, profile, name, local.random(), local.random()))

        rounded = np.array([1.00000003], dtype=np.float64)
        observed = []

        def params(families, scale, rng, jitter):
            profile = next(profile for profile, group in bench.PROFILES.items() if group is families)
            self.assertEqual(jitter, (0.7, 1.3))
            return dict(profile=profile, scale=scale, draw=rng.random())

        def render(name, nuisance, grid, rng, max_nu_gap):
            self.assertEqual(max_nu_gap, 0.151)
            self.assertEqual(grid.bias.size, 188)
            observed.append((nuisance["scale"], nuisance["profile"], name, nuisance["draw"], rng.random()))
            return dict.fromkeys(bench.MEASUREMENTS, rounded)

        with (patch.object(bench.ch, "load_theory", side_effect=lambda name: name),
              patch.object(bench, "params_for", side_effect=params),
              patch.object(bench, "make_pseudo", side_effect=render)):
            cases = list(bench.synthetic_cases(self.baseline, repeats=2))
        self.assertEqual(len(cases), 24)
        self.assertEqual(expected, [(case.answer["level"], *row) for case, row in zip(cases, observed, strict=True)])
        self.assertEqual([case.id for case in cases], [f"synthetic_{i:04d}" for i in range(1, 25)])
        for case in cases:
            self.assertEqual(case.sample["bias"][0], rounded[0])
            for key in ("gate", "didv", "current"):
                self.assertEqual(case.sample[key].dtype, np.float64)
                self.assertEqual(case.sample[key][0], 1)

    def test_evaluate_uses_official_weights_and_keeps_truth_out_of_matcher(self):
        # Easy cases score one point each in near-hit rate, while the hard case weighs three times as much.
        measured = [
            [("A", 0.9), ("B", 0.6), ("C", 0.5)],
            [("A", 0.9), ("B", 0.85), ("C", 0.6)],
            [("C", 0.9), ("A", 0.89), ("B", 0.7)],
        ]
        corrected = [measured[0], [("B", 0.9), ("A", 0.8), ("C", 0.7)], [("A", 0.95), ("C", 0.9), ("B", 0.7)]]

        def rank(sample, *, method, limit):
            self.assertEqual(set(sample), {"gate"})
            self.assertIsNone(limit)
            table = measured if method == "baseline" else corrected
            return [_candidate(name, value) for name, value in table[sample["gate"][0]]]

        cases = [bench.Case(str(i), dict(gate=np.array([i]), id="concealed", truth=name),
                            dict(self.labels[name], cascade=name, level=level, profile="mixed"))
                 for i, (name, level) in enumerate((("A", "easy"), ("B", "easy"), ("A", "hard")))]
        matcher = SimpleNamespace(baseline=self.baseline, rank=rank)
        result = bench.evaluate(matcher, cases, methods=("baseline", "affine"))
        json.dumps(result, allow_nan=False)
        baseline = result["methods"]["baseline"]
        summary = baseline["overall"]
        self.assertEqual((summary["exact"], summary["near"], summary["near_only"], summary["miss"]), (1, 2, 1, 1))
        self.assertEqual(summary["weighted_score"], 25)
        self.assertEqual(summary["truth_top_k"], {"1": 1, "3": 3, "5": 3})
        self.assertEqual(baseline["by_level_profile"]["hard"]["mixed"]["miss"], 1)
        self.assertEqual(baseline["by_profile"]["mixed"]["n"], 3)
        self.assertEqual(baseline["confidence"]["near_score_gap_for_near"]["auroc"], 1)
        self.assertEqual(baseline["miss_ids"], ["2"])
        self.assertEqual(result["comparisons"]["affine"], dict(reference="baseline", weighted_score_delta=75,
                                                             exact_gains=2, exact_losses=0,
                                                             near_gains=1, near_losses=0))


if __name__ == "__main__":
    unittest.main()
