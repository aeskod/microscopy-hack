"""Run the sweep benchmark with synthetic solver outputs and real NPZ files."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import benchmark_sweep_gpu as benchmark


class SweepBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "benchmark"
        self.calls = []
        self.clock = 0.
        self.fail_fill = False
        self.stderr = io.StringIO()
        self.rng = np.random.default_rng(99)
        cupy = Mock(__version__="test")
        cupy.cuda.runtime.getDeviceCount.return_value = 1
        cupy.cuda.runtime.getDeviceProperties.return_value = {"name": b"test GPU"}
        self.enterContext(patch.dict(sys.modules, {
            "cupy": cupy, "dmft_ipt": SimpleNamespace(rng=self.rng),
            "ipt_gpu": SimpleNamespace(solve_hybrid=self.solver("hybrid"),
                                       solve_resident=self.solver("resident"),
                                       solve_accelerated=self.solver("accelerated")),
        }))
        self.enterContext(patch.object(sys, "path", sys.path.copy()))
        self.enterContext(patch.object(benchmark, "perf_counter", lambda: self.clock))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(self.stderr))

    def solver(self, name):
        def solve(nu, temperature, sample_len, wmax, dw, *, seed, maxit, rng_seed, mixed=None, **kwargs):
            gen = self.rng if rng_seed is None else np.random.default_rng(rng_seed)
            self.calls.append((name, nu, maxit, seed, rng_seed, mixed, gen.random()))
            self.clock += {"hybrid": 2, "resident": 1, "accelerated": .125}[name]
            converged = not (nu == .1 and rng_seed is None or nu == .2 and (maxit != 150 or self.fail_fill))
            local = np.full((3, 12), -1j, complex)
            if name in ("resident", "accelerated"):
                local[:, 8:] *= 1.25
                local[:, :8] *= 1.5
            if name == "accelerated":
                local[:, 8:] *= 1.01
                local[:, :8] *= 1.02
            return dict(converged=converged, nu=nu, w=np.arange(3), Gloc=local, sig=-1j,
                        dm=np.eye(12), mu=0., hist=np.zeros((2, 10)))

        return solve

    def test_grouped_sweeps_include_retries_fill_and_spectrum_maps(self):
        rc = benchmark.main(["--output-root", str(self.root), "--repeat", "2", "--min-speedup", "2"])
        self.assertEqual(rc, 0)
        report = json.loads((self.root / "report.json").read_text())
        self.assertTrue(report["all_converged"])
        self.assertEqual(report["speedup"], 2.)
        self.assertEqual(report["median_solver_seconds"], {"hybrid": 88., "resident": 44.})
        self.assertEqual(report["runs"]["hybrid"][0]["iterations"], 88)
        self.assertEqual(len(list((self.root / "hybrid_01").glob("nu_*.npz"))), 39)
        self.assertTrue((self.root / "resident_02" / "unconverged" / "nu_+0.20.npz").exists())
        for pair in report["relative_l2"]:
            self.assertEqual(len(pair["points"]), 39)
            self.assertAlmostEqual(pair["overall"]["A_f"], .25)
            self.assertAlmostEqual(pair["overall"]["A_c"], .5)
            self.assertAlmostEqual(pair["points"][2]["A_f"], .25)
        self.assertEqual([call[0] for call in self.calls], ["hybrid"] * 89 + ["resident"] * 89)
        self.assertTrue(all(call[5] is True for call in self.calls if call[0] == "resident"))
        first_draws = [call[6] for call in self.calls if call[1] == 0 and call[2] != 1]
        self.assertEqual(first_draws, [np.random.default_rng(1).random()] * 4)
        with self.assertRaises(SystemExit):
            benchmark.main(["--output-root", str(self.root)])

    def test_fp64_unconverged_points_fail_and_preserve_the_report(self):
        self.fail_fill = True
        rc = benchmark.main(["--output-root", str(self.root), "--repeat", "1", "--fp64"])
        self.assertEqual(rc, 1)
        self.assertTrue(all(call[5] is False for call in self.calls if call[0] == "resident"))
        report = json.loads((self.root / "report.json").read_text())
        self.assertFalse(report["all_converged"])
        self.assertEqual(report["runs"]["resident"][0]["failed_points"], [.2])
        self.assertEqual(report["relative_l2"][0]["overall"], {"A_f": None, "A_c": None})

    def test_abort_retains_completed_checkpoints(self):
        def stop_after_one(nu, *args, **kwargs):
            if nu != 0:
                raise RuntimeError("stop")
            return self.solver("resident")(nu, *args, **kwargs)
        self.root.mkdir()
        run = benchmark.run_sweep(stop_after_one, self.root / "aborted", True)
        self.assertEqual(run["error"], "stop")
        self.assertEqual(run["failed_points"], list(benchmark.TARGETS[1:]))

    def test_accelerated_compares_to_mixed_resident_with_same_checkpoint_handling(self):
        rc = benchmark.main(["--output-root", str(self.root), "--repeat", "1", "--accelerated",
                             "--min-speedup", "5", "--max-relative-l2", ".03"])
        self.assertEqual(rc, 0)
        report = json.loads((self.root / "report.json").read_text())
        self.assertEqual((report["baseline"], report["candidate"]), ("resident", "accelerated"))
        self.assertEqual(report["speedup"], 8)
        self.assertTrue(report["spectra_valid"])
        self.assertEqual(set(report["runs"]), {"resident", "accelerated"})
        comparison, = report["relative_l2"]
        self.assertAlmostEqual(comparison["overall"]["A_f"], .01)
        self.assertAlmostEqual(comparison["overall"]["A_c"], .02)
        for name, mixed in (("resident", True), ("accelerated", None)):
            self.assertEqual(comparison[name], f"{name}_01")
            calls = [call for call in self.calls if call[0] == name]
            self.assertEqual(len(calls), 45)
            self.assertTrue(all(call[5] is mixed for call in calls))
            self.assertIsInstance(calls[2][3], dict)

    def test_seed_map_is_used_at_each_filling(self):
        seeds = self.root.parent / "input"
        seeds.mkdir()
        for nu in benchmark.TARGETS:
            np.savez(benchmark.point_path(seeds, nu), w=np.arange(3), dm=np.eye(12), mu=nu + 1.,
                     sig=-1j, nu=nu, converged=True)
        for flag in ("--candidate-seed-dir", "--seed-dir"):
            self.calls.clear()
            dest = self.root / flag
            self.assertEqual(benchmark.main(["--output-root", str(dest), "--repeat", "1",
                                             "--accelerated", flag, str(seeds), "--max-relative-l2", ".03"]), 0)
            for name, nu, maxit, seed, *_ in self.calls:
                if maxit in (1, 150):
                    continue
                if name == "accelerated" or flag == "--seed-dir":
                    self.assertEqual(float(seed["mu"]), nu + 1.)
                elif nu == 0.:
                    self.assertIsNone(seed)

    def test_accelerated_requires_agreement_even_without_explicit_limits(self):
        rc = benchmark.main(["--output-root", str(self.root), "--repeat", "1", "--accelerated"])
        self.assertEqual(rc, 1)
        report = json.loads((self.root / "report.json").read_text())
        self.assertEqual(report["settings"]["max_relative_l2"], .01)
        self.assertEqual(report["settings"]["max_point_relative_l2"], .05)
        self.assertFalse(report["spectra_valid"])
        self.assertTrue(report["all_converged"])

    def test_accelerated_checks_spectra_before_speed_threshold(self):
        rc = benchmark.main(["--output-root", str(self.root), "--repeat", "1", "--accelerated",
                             "--min-speedup", "10", "--max-relative-l2", ".03", "--max-point-relative-l2", ".015"])
        self.assertEqual(rc, 1)
        report = json.loads((self.root / "report.json").read_text())
        self.assertTrue(report["all_converged"])
        self.assertFalse(report["spectra_valid"])
        self.assertEqual(len(report["spectrum_failures"]), 39)
        self.assertIn("Spectral comparison failed", self.stderr.getvalue())
        self.assertNotIn("below target", self.stderr.getvalue())

    def install_parallel(self, temperature=11.6, missing=(), reference_scale=1.):
        seeds = self.root.parent / "seeds"
        reference = self.root.parent / "reference"
        seeds.mkdir()
        reference.mkdir()
        local = np.full((3, 12), -1.5j * 1.02, complex)
        local[:, 8:] = -1.25j * 1.01
        for nu in benchmark.TARGETS:
            fields = dict(w=np.arange(3), dm=np.eye(12), mu=nu + 1., sig=-1j,
                          nu=nu, converged=True, hist=np.zeros((2, 10)))
            np.savez(benchmark.point_path(seeds, nu), **fields, T=11.7)
            np.savez(benchmark.point_path(reference, nu), **fields,
                     Gloc=reference_scale * local, T=temperature)

        def parallel_forward(args, paths, *, verbose):
            self.assertEqual(args.seed_dir, seeds)
            self.assertEqual(tuple(paths), benchmark.TARGETS)
            self.assertFalse(verbose)
            self.assertEqual(args.T, 11.6)
            self.clock += 1.
            for nu, path in paths.items():
                if nu in missing:
                    continue
                np.savez(path, w=np.arange(3), dm=np.eye(12), mu=nu + 1., sig=-1j,
                         nu=nu, converged=nu != .2, hist=np.zeros((2, 10)), Gloc=local, T=args.T)
            return dict(failed_points=[.2, *missing], iterations=78, solver_calls=39,
                        failed_solver_calls=0, solver_seconds=.75)

        warm = Mock()
        self.enterContext(patch.dict(sys.modules, {
            "scripts.parallel_sweep": SimpleNamespace(warm_parallel=warm, parallel_forward=parallel_forward),
        }))
        args = ["--parallel", "--seed-dir", str(seeds), "--reference-dir", str(reference),
                "--output-root", str(self.root), "--repeat", "2", "--min-speedup", "3"]
        return args, warm

    def test_parallel_requires_shared_input(self):
        with self.assertRaises(SystemExit):
            benchmark.main(["--parallel", "--output-root", str(self.root)])
        self.assertIn("--parallel requires --seed-dir", self.stderr.getvalue())
        self.assertFalse(self.root.exists())

    def test_parallel_times_fill_and_checks_independent_reference(self):
        args, warm = self.install_parallel(reference_scale=1.001)
        self.assertEqual(benchmark.main(args), 0)
        warm.assert_called_once()
        self.assertEqual(warm.call_args.args[0].seed_dir, self.root.parent / "seeds")
        report = json.loads((self.root / "report.json").read_text())
        self.assertEqual((report["baseline"], report["candidate"]), ("accelerated", "parallel"))
        for name, parallel_run in zip(("parallel_01", "parallel_02"), report["runs"]["parallel"], strict=True):
            self.assertEqual(parallel_run["directory"], name)
            self.assertEqual(parallel_run["solver_calls"], 41)
            self.assertEqual(parallel_run["iterations"], 82)
            self.assertEqual(parallel_run["solver_seconds"], 1.)
            self.assertEqual(parallel_run["seconds"], 1.25)
            self.assertEqual(len(list((self.root / name).glob("nu_*.npz"))), 39)
            self.assertTrue((self.root / name / "unconverged" / "nu_+0.20.npz").is_file())
        self.assertAlmostEqual(report["speedup"], 4.4)
        self.assertTrue(report["spectra_valid"])
        for reference in report["reference_relative_l2"]:
            self.assertAlmostEqual(reference["overall"]["A_f"], .001 / 1.001)
            self.assertAlmostEqual(reference["overall"]["A_c"], .001 / 1.001)

    def test_parallel_reference_fails_on_unexpected_temperature(self):
        args, _ = self.install_parallel(temperature=11.7)
        self.assertEqual(benchmark.main(args), 1)
        report = json.loads((self.root / "report.json").read_text())
        self.assertTrue(report["all_converged"])
        self.assertFalse(report["spectra_valid"])
        self.assertIn("expected T=11.6 K", report["spectrum_failures"][0])

    def test_parallel_missing_checkpoint_is_a_failed_point(self):
        args, _ = self.install_parallel(missing=(0.,))
        self.assertEqual(benchmark.main(args), 1)
        report = json.loads((self.root / "report.json").read_text())
        self.assertFalse(report["all_converged"])
        self.assertEqual(report["runs"]["parallel"][0]["failed_points"], [0.])

    def test_parallel_requires_spectral_agreement_with_reference(self):
        args, _ = self.install_parallel(reference_scale=.9)
        self.assertEqual(benchmark.main(args), 1)
        report = json.loads((self.root / "report.json").read_text())
        self.assertTrue(report["all_converged"])
        self.assertFalse(report["spectra_valid"])
        self.assertIn("Reference comparison", report["spectrum_failures"][0])
