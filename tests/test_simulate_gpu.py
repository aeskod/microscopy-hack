"""Output checks also run in the CPU-only development environment."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.simulate_gpu import check, fill_missing, map_seed, parse_args, solve_with_retries


class OutputTests(unittest.TestCase):
    def test_fill_preserves_original_and_alternative(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            sys, "argv", ["simulate_gpu.py", "sweep", "--dir", str(Path(tmp) / "new"), "--fill"]
        ):
            args = parse_args()
            args.dir.mkdir()
            paths = {n: args.dir / f"nu_{n:+.2f}.npz" for n in (0., .2, .4)}

            def result(n, amplitude):
                return dict(converged=True, w=np.arange(3), nu=n, sig=-1j, dm=n, mu=n,
                            Gloc=np.full((3, 12), -1j*amplitude), hist=[0.])

            for n, path in paths.items():
                np.savez(path, **(result(n, 1.) | {"converged": n != .2}))
            solver = Mock(side_effect=[result(.2, 3.), result(.2, 1.1)])
            fill_missing(solver, args, paths)
            with np.load(paths[.2]) as best, np.load(args.dir / "alt" / paths[.2].name) as alt:
                self.assertEqual(str(best["seed_from"]), "avg")
                self.assertEqual(str(alt["seed_from"]), "right")
            with np.load(args.dir / "unconverged" / paths[.2].name) as original:
                self.assertFalse(bool(original["converged"]))

    def test_converged_retry_wins_even_with_larger_self_energy_residual(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            sys, "argv", ["simulate_gpu.py", "sweep", "--dir", str(Path(tmp) / "new")]
        ):
            args = parse_args()
        solver = Mock(side_effect=[
            dict(nu=.2, converged=False, hist=np.array([[0.]*7 + [.001, .01]])),
            dict(nu=.2, converged=True, hist=np.array([[0.]*7 + [.003, .0001]])),
        ])
        result = solve_with_retries(solver, args, .2, "previous.npz")
        self.assertTrue(result["converged"])
        self.assertEqual(result["attempt"], 1)
        self.assertEqual([c.kwargs["rng_seed"] for c in solver.call_args_list], [None, 1001])
        self.assertTrue(all(c.kwargs["seed"] == "previous.npz" for c in solver.call_args_list))

    def test_map_seed_checks_input_before_solve(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            directory = Path(tmp)
            seed = directory / "nu_+0.20.npz"
            for nu, converged in [(.1, True), (.2, False), (np.nan, True)]:
                np.savez(seed, nu=nu, converged=converged)
                with self.assertRaises(ValueError):
                    map_seed(directory, .2)
            args = ["simulate_gpu.py", "sweep", "--dir", str(directory / "new"),
                    "--accelerated", "--seed-dir", str(directory)]
            with patch.object(sys, "argv", args):
                self.assertTrue(parse_args().accelerated)
            for other in (["--seed", str(seed)], ["--mixed"], ["--hybrid"]):
                with patch.object(sys, "argv", args + other), self.assertRaises(SystemExit):
                    parse_args()

    def test_sweep_filename_precision(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            args = ["simulate_gpu.py", "sweep", "--dir", str(Path(tmp) / "new")]
            for key, value in [("--start", "0.005"), ("--step", "0.015"), ("--step", "-0.1")]:
                with self.subTest(key=key, value=value), patch.object(sys, "argv", args + [key, value]):
                    with self.assertRaises(SystemExit):
                        parse_args()

    def test_incomplete_or_invalid_results(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            path = Path(tmp) / "point.npz"
            self.assertFalse(check(path, .2))
            data = dict(converged=True, nu=.2, sig=-1j, dm=0., Gloc=-.2j, hist=[0.])
            np.savez(path, **data)
            self.assertTrue(check(path, .2))
            for change in [dict(converged=False), dict(nu=.21), dict(Gloc=np.nan)]:
                with self.subTest(change=change):
                    np.savez(path, **(data | change))
                    self.assertFalse(check(path, .2))
