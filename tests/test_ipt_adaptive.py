"""Numerical and control-flow checks for adaptive mixing."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOLVER_PATHS = [str(ROOT / "src"), str(ROOT / "external/tbg-ipt/src")]
with patch.object(sys, "path", SOLVER_PATHS + sys.path):
    import dmft_ipt
    import ipt_adaptive as adaptive
    import thf


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, "path", SOLVER_PATHS + sys.path))
        self.enterContext(patch.dict(os.environ, IPT_NPROC="1", IPT_BACKEND="numba"))

    def test_complex_secant_and_degenerate_difference(self):
        previous = adaptive.Residual(np.array([1+1j]), np.zeros(2), 1.)
        current = adaptive.Residual(np.array([.5+1j]), np.zeros(2), 1.)
        options = (.1, (.03, .4), .005, .0005)
        self.assertAlmostEqual(adaptive.aitken(previous, current, *options), .2)
        self.assertEqual(adaptive.aitken(previous, previous, *options), .1)
        # Repeating identical frequencies must not drown out the density.
        def step(n):
            a = adaptive.Residual(np.ones(n), np.array([.1]), 1.)
            b = adaptive.Residual(np.full(n, .5), np.array([.2]), 1.)
            return adaptive.aitken(a, b, *options)
        self.assertEqual(step(1), .03)
        self.assertEqual(step(2401), step(1))

    def test_reject_invalid_bounds_and_failed_seed(self):
        for bounds in [(0., .1), (.2, .1), (.1, 1.1), (.1, np.nan)]:
            with self.assertRaises(ValueError):
                adaptive.solve(0., amix=bounds)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "failed.npz"
            np.savez(path, converged=False)
            with self.assertRaisesRegex(ValueError, "Unconverged"):
                adaptive.solve(0., sample_len=1, seed=path)

    def test_failed_trial_restarts_from_unchanged_state(self):
        calls = []

        def evaluate(lat, nu, sig, field, nf, mu, full_c):
            calls.append(sig[0])
            if len(calls) == 2:
                raise FloatingPointError
            return mu, dict(dm=thf.symmetric_dm(0.)["up"], nf=.5, nu=nu,
                            Gf=sig, Gloc=np.zeros((len(sig), 12)))

        def step(g, sig, *args):
            return sig + 1, dict(mut=0., n0=.5, nn=.5, a=1.)
        with patch.object(dmft_ipt, "find_mu", evaluate), patch.object(dmft_ipt, "_ipt_consistent", step):
            r = adaptive.solve(0., sample_len=1, maxit=1, amix=(.05, .15), verbose=False)
        np.testing.assert_allclose(calls, [-1j, .1-1j, .05-1j, .05-1j])
        np.testing.assert_array_equal(r["backtracks"], [1])
        self.assertFalse(r["converged"])

    def test_final_pass_can_veto_convergence(self):
        for failure in ("nu", "sig", "dm"):
            def evaluate(lat, nu, sig, field, nf, mu, full_c):
                dm = thf.symmetric_dm(0.)["up"].copy()
                if full_c and failure == "dm":
                    dm[0, 0] += .01
                return mu, dict(dm=dm, nf=.5, nu=nu + (.01 if full_c and failure == "nu" else 0),
                                Gf=sig + (1 if full_c and failure == "sig" else 0),
                                Gloc=np.zeros((len(sig), 12)))

            def step(g, *args):
                return g, dict(mut=0., n0=.5, nn=.5, a=1.)
            with self.subTest(failure=failure), patch.object(dmft_ipt, "find_mu", evaluate), \
                    patch.object(dmft_ipt, "_ipt_consistent", step):
                result = adaptive.solve(0., sample_len=1, maxit=2, verbose=False)
                self.assertFalse(result["converged"])
                self.assertEqual(len(result["hist"]), 2)

    def test_real_cpu_replay_and_saved_state_residual(self):
        options = dict(sample_len=1, dw=1., maxit=150, verbose=False)
        result = adaptive.solve(0., **options)
        self.assertTrue(result["converged"])
        self.assertEqual(len(result["hist"]), len(result["alphas"]))
        low, high = result["amix"]
        self.assertTrue(np.all((low <= result["alphas"]) & (result["alphas"] <= high)))
        self.assertGreater(np.ptp(result["alphas"]), 0.)
        repeat = adaptive.solve(0., **options)
        for key in ("sig", "dm", "alphas", "hist", "Gloc"):
            np.testing.assert_array_equal(result[key], repeat[key])
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp) / "check.npz"
            np.savez(seed, **result)
            check = dmft_ipt.solve(0., **(options | dict(maxit=1)), seed=seed)
        # The upstream history measures the state BEFORE mixing.
        np.testing.assert_allclose(check["hist"][0, 7:], result["hist"][-1, 7:], atol=1e-12)

    @unittest.skipUnless(os.getenv("RUN_GPU_TESTS") == "1", "requires CUDA")
    def test_cuda_fp64_matches_cpu(self):
        from ipt_gpu import GpuLattice
        options = dict(sample_len=1, dw=1., maxit=150, verbose=False)
        cpu = adaptive.solve(0., **options)
        gpu = adaptive.solve(0., lattice=GpuLattice, **options)
        self.assertTrue(cpu["converged"] and gpu["converged"])
        for key in ("sig", "dm", "hist", "alphas", "Gloc", "nu"):
            np.testing.assert_allclose(gpu[key], cpu[key], rtol=1e-7, atol=1e-8, equal_nan=False)
