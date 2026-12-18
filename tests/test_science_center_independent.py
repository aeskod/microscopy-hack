import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.science_ipt_center_independent import (
    center_estimate, certified_bias, certify_filter, finished_run, fit_filter, pole_controls,
)


class CenterIndependentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.filters = {n: fit_filter(n) for n in (32, 48)}
        cls.certs = {n: certify_filter(a) for n, a in cls.filters.items()}

    def test_uniform_bound_and_gain(self):
        beta = 1.0003894932539297
        for n, coeff in self.filters.items():
            with self.subTest(n=n):
                bound = certified_bias(beta, self.certs[n])
                self.assertLess(bound, 4e-6)
                self.assertLess(np.linalg.norm(coeff) * 2 / np.pi, 1.12)
                poles = pole_controls(coeff, beta)
                self.assertLessEqual(poles["worst_pole_error"], bound)
                for mixture in poles["mixtures"]:
                    self.assertLessEqual(abs(mixture["exact"] - mixture["estimate"]), bound)
                self.assertGreater(poles["alternating_max_error"], 1e-3)

    def test_odd_spectral_part_does_not_change_midpoint(self):
        n = 32
        frequencies = np.pi * (2*np.arange(n) + 1)
        energies = np.array([-7., -2., 4.])
        mass = np.array([.15, .70, .15])
        plus = mass @ (1 / (1j*frequencies - energies[:, None]))
        minus = mass @ (1 / (1j*frequencies + energies[:, None]))
        np.testing.assert_allclose(center_estimate([plus, minus], self.filters[n]),
                                   center_estimate(plus, self.filters[n]), atol=0, rtol=1e-15)
        with self.assertRaises(ValueError):
            center_estimate(plus[:-1], self.filters[n])

    def test_held_out_and_frozen_input(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            run = dict(settings=dict(model="test", beta=1.), frequencies=32, chains=2, blocks=2,
                       steps=1, verify=2, nu=2.9, seed=452)
            (folder / "run.json").write_text(json.dumps(dict(settings=run)))
            with (folder / "steps.csv").open("w", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["step", "held_out", "g0_re", "g0_im"])
                writer.writerow([0, False, 0., 0.])  # The corresponding training file is absent.
                writer.writerows([[1, True, 0., -.25], [2, True, 0., -.25]])
            green = np.full((2, 2, 32), -.25j)
            for step in (1, 2):
                np.savez(folder / f"step_{step:03d}.npz", green=green, bath_in=[1.],
                         delta_in=[-1.j], mu_f_in=0., mu_c_in=0., nu=2.9)
            result = finished_run(folder, self.filters, self.certs)
            self.assertEqual(result["results"][32]["chain_count"], 4)
            self.assertNotIn(48, result["results"])
            self.assertEqual(len(result["inputs"]), 2)
            np.savez(folder / "step_002.npz", green=green, bath_in=[2.],
                     delta_in=[-1.j], mu_f_in=0., mu_c_in=0., nu=2.9)
            with self.assertRaisesRegex(ValueError, "changed frozen input"):
                finished_run(folder, self.filters, self.certs)


if __name__ == "__main__":
    unittest.main()
