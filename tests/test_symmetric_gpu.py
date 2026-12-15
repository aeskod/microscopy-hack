"""Check the reduced resolvent independently of convergence and mixing."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if os.getenv("RUN_GPU_TESTS") == "1":
    ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external/tbg-ipt/src")]
    import dmft_ipt
    import cupy as cp
    import ipt_gpu
    import thf
    from ipt import grid
    from ipt_gpu import symmetric
    from lattice import Lattice


@unittest.skipUnless(os.getenv("RUN_GPU_TESTS") == "1", "requires CUDA")
class SymmetricTests(unittest.TestCase):
    def setUp(self):
        if thf.T0 or not thf.TERMS <= {"lmf", "u2"}:
            self.skipTest("model uses the general GPU path")

    def test_partial_warp_does_not_write_past_occupied_frequencies(self):
        ks, wt = thf.sample_BZ_direct(2)
        w = grid(300., .25)
        lat = symmetric.Workspace(ks, wt, w, 1 / (10 * thf.KB), 1.)
        self.assertNotEqual(lat.occupied % 4, 0)
        self.assertGreater(len(w) - lat.occupied, 3)
        with lat.stream:
            lat.state.fill(0.)
            lat.sig.fill(1.)
            lat.partial = cp.full(lat.occupied + 3, 123456., dtype=cp.float64)
            lat.trial(0)
            values = lat.partial.get()
        self.assertNotEqual(values[lat.occupied - 1], 123456.)
        np.testing.assert_array_equal(values[lat.occupied:], 123456.)

    def test_reduction_matches_direct_inverse(self):
        # The larger grid includes more than 32 symmetry orbits per frequency.
        for sample in (1, 6, 8):
            ks, wt = thf.sample_BZ_direct(sample)
            w = grid(150., 1.5)
            args = ks, wt, thf.SBhamiltonian(), w, .91, .83
            reference = Lattice(*args)
            reference.nproc, reference.backend = 1, "numpy"
            fast = symmetric.lattice(*args)
            dm = symmetric.density(.49, .52, .536, -.011, .091)
            spins = {"up": dm, "down": dm}
            hmf = thf.mean_field_terms(spins, "up")
            shifts = symmetric.mean_field(spins, "up")
            for mu in (-16.2, 11.1):
                sig = -0.41j + 11. / (w - 4. + 1.3j)
                cpu = reference.green_sum(mu, sig, hmf, .536)
                actual_mu, gpu = fast.evaluate(cpu["nu"], sig, shifts, .536, mu, 1e-4, True)
                self.assertEqual(actual_mu, mu)
                for key in ("dm", "nf", "nu", "Gloc", "Gf"):
                    with self.subTest(sample=sample, mu=mu, key=key):
                        np.testing.assert_allclose(gpu[key], cpu[key], atol=1e-11, rtol=1e-10,
                                                   equal_nan=False)

    def test_long_secant_search(self):
        ks, wt = thf.sample_BZ_direct(3)
        w = grid(300., .5)
        args = ks, wt, thf.SBhamiltonian(), w, 1., 1.
        sig = np.full(w.shape, -1j)
        ref = Lattice(*args)
        ref.backend, ref.nproc = "numba", 1
        fast = symmetric.lattice(*args)
        spins = thf.symmetric_dm(0.)
        with patch.object(ref, "green_sum", wraps=ref.green_sum) as calls:
            x, expected = dmft_ipt.find_mu(ref, 1.1, sig, thf.mean_field_terms(spins, "up"),
                                            .5, -75., full_c=True)
        self.assertGreater(calls.call_count, 6)
        y, actual = fast.evaluate(1.1, sig, symmetric.mean_field(spins, "up"), .5, -75., 1e-4, True)
        self.assertAlmostEqual(x, y, delta=1e-8)
        np.testing.assert_allclose(actual["Gloc"], expected["Gloc"], atol=1e-9, rtol=1e-9)

    def test_asymmetric_positional_seed_uses_general_solver(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp) / "seed.npz"
            dm = np.eye(12, dtype=complex)
            dm[3, 3] = .75
            np.savez(seed, dm=dm)
            with patch.object(ipt_gpu, "_general") as general:
                ipt_gpu.solve_gpu(0., 11.6, 6, 300., .25, 1., .3, 60, .005, .0005, seed)
                general.assert_called_once()
