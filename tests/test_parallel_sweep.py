"""Regression coverage for concurrent seeded sweeps and native NPZ output."""
import contextlib
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from scripts import gpu_batch, native_writer, simulate_gpu


class ParallelOptionsTests(unittest.TestCase):
    def test_needs_seed_map_and_owns_backend(self):
        with TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            cmd = ["simulate_gpu.py", "sweep", "--parallel", "--dir", str(Path(d) / "result")]
            for args in ([], ["--seed-dir", d, "--mixed"], ["--seed-dir", d, "--eta_s", ".25"],
                         ["--seed-dir", d, "--accelerated"]):
                with patch.object(sys, "argv", cmd + args), self.assertRaises(SystemExit):
                    simulate_gpu.parse_args()
            with patch.object(sys, "argv", cmd + ["--seed-dir", d]):
                self.assertTrue(simulate_gpu.parse_args().parallel)
            self.assertEqual(gpu_batch.job_options(["--parallel", "--seed-dir", d], "sweep"),
                             ("--parallel", "--seed-dir", d))
            with self.assertRaises(ValueError):
                gpu_batch.job_options(["--parallel"], "point")

    def test_writer(self):
        a = dict(converged=True, nu=.2, sig=np.array([-1j]), dm=np.eye(2, dtype=">f8"),
                 Gloc=np.ones((3, 12), order="F"), hist=np.zeros((4, 10)), label="фаза", empty=np.zeros(0))
        with TemporaryDirectory() as d:
            for mode in ("auto", "fallback"):
                with self.subTest(mode=mode):
                    path = Path(d) / (mode + ".npz")
                    use = patch.object(native_writer, "native_writer", return_value=None)
                    with use if mode == "fallback" else contextlib.nullcontext():
                        self.assertTrue(native_writer.write_point(path, .2, a))
                        with self.assertRaises(FileExistsError):
                            native_writer.write_point(path, .2, a)
                    with ZipFile(path) as archive, np.load(path, allow_pickle=False) as saved:
                        self.assertIsNone(archive.testzip())
                        self.assertEqual(set(saved.files), set(a))
                        for k in a:
                            np.testing.assert_array_equal(saved[k], a[k], strict=True)
            with self.assertRaises(ValueError):
                native_writer.write_point(Path(d) / "bad.npz", .2, a | {"value": np.array([{}])})


@unittest.skipUnless(os.getenv("RUN_GPU_TESTS") == "1", "requires CUDA")
class ParallelCudaTests(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[1]
        self.enterContext(patch.object(sys, "path", [str(base / "src"), str(base / "external/tbg-ipt/src"), *sys.path]))
        from ipt_gpu import solve_accelerated, parallel
        from scripts.parallel_sweep import parallel_forward
        self.solve, self.forward = solve_accelerated, parallel_forward
        self.enterContext(patch.object(parallel, "_MAX_STREAMS", 2))
        self.enterContext(patch.object(parallel, "_INPUT_CHUNK", 1))
        self.input = Path(self.enterContext(TemporaryDirectory()))
        self.targets = (.1, .2, .3)
        for nu in self.targets:
            r = self.solve(nu, mix=.1, maxit=200, verbose=False)
            self.assertTrue(r["converged"])
            np.savez(self.input / f"nu_{nu:+.2f}.npz", **r)

    def run_map(self, name, order, maxit=100, retries=0):
        directory = self.input / name
        directory.mkdir()
        paths = {n: directory / f"nu_{n:+.2f}.npz" for n in order}
        with patch.object(sys, "argv", ["simulate_gpu.py", "sweep", "--parallel", "--seed-dir",
                                       str(self.input), "--dir", str(self.input / "unused"),
                                       "--maxit", str(maxit), "--retries", str(retries)]):
            args = simulate_gpu.parse_args()
        return paths, self.forward(args, paths)

    def test_exact_fixed_mix_replay_both_orders(self):
        for name, order in (("forward", self.targets), ("reverse", self.targets[::-1])):
            paths, result = self.run_map(name, order)
            self.assertEqual(result["failed_points"], [])
            self.assertEqual(result["solver_calls"], len(paths))
            for nu, path in paths.items():
                expected = self.solve(nu, mix=.1, amix=(.1, .1), maxit=100,
                                      seed=self.input / path.name, verbose=False)
                with np.load(path) as point:
                    self.assertEqual(int(point["attempt"]), 0)
                    for key in expected:
                        np.testing.assert_array_equal(point[key], expected[key], err_msg=key)

    def test_abort_during_input_then_retry(self):
        with self.assertRaises(FileNotFoundError):
            self.run_map("aborted", (.1, 1.1))
        _, result = self.run_map("next", self.targets)
        self.assertEqual(result["failed_points"], [])

    def test_gpu_error_uses_original_retry_policy(self):
        from ipt_gpu import parallel
        def fail_first(targets, load, on_result, **kwargs):
            load(targets)
            for target in targets:
                on_result(target, FloatingPointError("test failure"))
        with patch.object(parallel, "solve_group", fail_first):
            paths, stats = self.run_map("retry", self.targets, retries=1)
        self.assertEqual(stats["failed_solver_calls"], 3)
        self.assertEqual(stats["solver_calls"], 6)
        for path in paths.values():
            with np.load(path) as r:
                self.assertEqual(int(r["attempt"]), 1)
