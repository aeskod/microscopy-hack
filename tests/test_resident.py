"""Exercise the all-GPU iteration, including its host-visible state."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

if os.getenv("RUN_GPU_TESTS") == "1":
    ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external/tbg-ipt/src")]
    import dmft_ipt
    import thf
    from ipt_gpu import solve_accelerated, solve_gpu, solve_hybrid, solve_resident
    from ipt_gpu.resident import Unsupported


@unittest.skipUnless(os.getenv("RUN_GPU_TESTS") == "1", "requires CUDA")
class ResidentTests(unittest.TestCase):
    def setUp(self):
        if thf.T0 or not thf.TERMS <= {"lmf", "u2"}:
            self.skipTest("asymmetric model")

    def compare(self, reference, actual):
        self.assertEqual(reference.keys(), actual.keys())
        for key in ("sig", "dm", "Gloc", "Gf", "hist", "mu", "nf", "nu"):
            np.testing.assert_allclose(actual[key], reference[key], atol=2e-9, rtol=1e-9,
                                       equal_nan=False, err_msg=key)
        self.assertEqual(actual["converged"], reference["converged"])

    def test_rng_and_history_on_early_stop(self):
        rng = dmft_ipt.rng
        original = rng.bit_generator.state
        self.addCleanup(setattr, rng.bit_generator, "state", original)
        kw = dict(nu=.1, mix=-1., verbose=False, tol_sig=10., tol_dm=10., maxit=21)
        expected = solve_hybrid(**kw)
        after = rng.bit_generator.state
        rng.bit_generator.state = original
        actual = solve_gpu(**kw)
        self.assertEqual(len(actual["hist"]), 4)
        self.compare(expected, actual)
        self.assertEqual(rng.bit_generator.state, after)

    def test_long_search_and_nonstandard_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp) / "point.npz"
            w = np.arange(-600, 601)*.5
            np.savez(seed, w=w, sig=np.full(w.shape, -1j), dm=thf.symmetric_dm(0.)["up"], mu=-75.)
            kw = dict(nu=1.1, dw=.5, sample_len=3, maxit=2, seed=seed, mix=.2, verbose=False)
            self.compare(solve_hybrid(**kw), solve_resident(**kw))

    def test_mixed_and_final_double_precision(self):
        kw = dict(nu=.2, mix=-1., rng_seed=1, verbose=False, maxit=7)
        a = solve_resident(**kw, mixed=True)
        self.assertLess(abs(a["nu"] - kw["nu"]), 1e-4)
        # Reproduce the final search independently from the last mixed state.
        from ipt_gpu import symmetric
        lat = symmetric.lattice(*thf.sample_BZ_direct(6), None, a["w"], a["beta"], a["gamma_c"])
        shifts = symmetric.mean_field({"up": a["dm"]}, "up")
        mu, final = lat.evaluate(kw["nu"], a["sig"], shifts, a["nf"], a["hist"][-1, 1], 1e-4, True)
        self.assertAlmostEqual(mu, a["mu"], delta=1e-9)
        np.testing.assert_allclose(final["Gloc"], a["Gloc"], atol=1e-10, rtol=1e-9)

    def test_mixed_after_convergence(self):
        # The transient search can follow different roots at the same filling.
        # Test the final spectrum only after both solutions pass the stopping criteria.
        kw = dict(nu=.2, mix=-1., rng_seed=1, verbose=False, maxit=200)
        a = solve_resident(**kw, mixed=True)
        b = solve_resident(**kw)
        for result in (a, b):
            self.assertTrue(result["converged"])
            self.assertLess(abs(result["nu"] - kw["nu"]), 1e-4)
        self.assertLess(np.linalg.norm(a["Gloc"] - b["Gloc"]) / np.linalg.norm(b["Gloc"]), .001)

    def test_acceleration_resets_history_and_finalizes_in_double(self):
        from ipt_gpu import symmetric
        options = dict(maxit=200, mix=-1., rng_seed=1, verbose=False)
        a = solve_accelerated(.2, **options)
        self.assertTrue(a["converged"])
        self.assertLess(abs(a["nu"] - .2), 1e-4)
        self.assertLess(a["hist"][-1, 7], .005)
        self.assertLess(a["hist"][-1, 8], .0005)
        self.assertTrue((a["sig"].imag < 0.).all())
        solve_accelerated(.4, seed=a, maxit=11, verbose=False)
        b = solve_accelerated(.2, **options)
        for key in ("hist", "Gloc", "sig", "dm"):
            np.testing.assert_array_equal(a[key], b[key])
        # Re-evaluate the saved state directly in FP64 at the reported mu.
        lat = symmetric.lattice(*thf.sample_BZ_direct(6), None, a["w"], a["beta"], a["gamma_c"])
        shifts = symmetric.mean_field({"up": a["dm"]}, "up")
        mu, final = lat.evaluate(.2, a["sig"], shifts, a["nf"], a["mu"], 1e-4, True)
        self.assertAlmostEqual(mu, a["mu"], delta=1e-9)
        np.testing.assert_allclose(final["Gloc"], a["Gloc"], atol=1e-10, rtol=1e-9)

    def test_accelerated_first_update_and_short_replay(self):
        kw = dict(maxit=1, mix=.15, verbose=False)
        a = solve_accelerated(.2, **kw)
        self.assertFalse(a["converged"])
        self.assertEqual(len(a["hist"]), 1)
        b = solve_resident(.2, mixed=True, **kw)
        for key in ("sig", "dm", "hist"):
            np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=1e-10)

    def test_explicit_backend_limits(self):
        for options in (dict(eta_s=.25), dict(maxit=1025), dict(dw=.1)):
            with self.assertRaises(Unsupported):
                solve_resident(0., **options)
