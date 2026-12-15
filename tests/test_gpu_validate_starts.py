"""Check archive alignment and paired metrics without requiring CUDA."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from scripts import gpu_validate_starts as audit


class MatchTests(unittest.TestCase):
    def setUp(self):
        self.w = np.arange(4)
        self.official = dict(w=self.w, nu=np.array([.90003, 1.79992]), mu=[1, 2], n_f=[.25, .5],
                             A_f=np.ones((2, 4)), A_c=np.ones((2, 4)), sigma=np.ones((2, 4)))

    def test_match_actual_node_and_reject_missing_or_ambiguous(self):
        official = audit.official_slice(self.official, 1.8)
        self.assertEqual(official["nu"], 1.79992)
        self.assertEqual(official["mu"], 2)
        for nu in ([.1, .2], [1.79992, 1.80002]):
            with self.assertRaises(ValueError):
                audit.official_slice(self.official | {"nu": nu}, 1.8)

    def test_comparisons_use_full_spectra_and_signed_scalar_deltas(self):
        reference = audit.official_slice(self.official, .9)
        result = reference | {"A_f": np.full(4, 2), "A_c": np.zeros(4),
                              "mu": 0., "n_f": .5, "sigma": np.full(4, 1.+1j)}
        self.assertEqual(audit.compare(result, reference),
                         dict(A_f_rel_l2=1., A_c_rel_l2=1., mu_delta=-1.,
                              n_f_delta=.25, sigma_rel_l2=1.))
        with self.assertRaises(AssertionError):
            audit.compare(result | {"w": self.w+.01}, reference)

    def test_same_seed_and_random_schedule_on_each_solver(self):
        calls = []

        def solver(target, **kwargs):
            calls.append((target, kwargs))
            return dict(Gloc=np.zeros((4, 12)) - 1j, w=self.w, mu=1., nf=.25, nu=target,
                        sig=np.ones(4), hist=np.zeros((1, 10)), converged=False)

        initial = dict(w=self.w, dm=np.eye(12), sig=np.ones(4), mu=1.)
        args = SimpleNamespace(w=self.w, temperature=11.6, solvers=(solver,)*4,
                               reference={.9: audit.official_slice(self.official, .9)},
                               seed_files={(.9, "left"): Path("same_seed.npz")})
        records, hist = audit.solve_case(args, .9, initial, ("left", "one", 2002, 1, True))
        self.assertEqual(set(hist), {"cpu", "fp64", "mixed", "accelerated"})
        self.assertEqual(calls[0][1]["seed"], Path("same_seed.npz"))
        for _, call in calls[1:]:
            self.assertIs(call["seed"], initial)
        remaining = [{k: v for k, v in call.items() if k != "seed"} for _, call in calls]
        self.assertTrue(all(options == remaining[0] for options in remaining))
        self.assertEqual(records[-1]["cpu_A_f_rel_l2"], 0.)
        self.assertFalse(records[-1]["converged"])

    def test_writer_leaves_errors_in_table(self):
        with TemporaryDirectory() as scratch:
            out = Path(scratch)
            audit.write_report(out, {"example": True},
                               [{"target": .9, "fail": False}, {"target": 1.8, "error": "failed"}], [])
            self.assertIn("1.8,,failed", (out / "paired.csv").read_text())
            self.assertIn('"error": "failed"', (out / "paired.json").read_text())


if __name__ == "__main__":
    unittest.main()
