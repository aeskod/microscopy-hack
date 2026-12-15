"""Opt-in CPU/GPU numerical parity checks (RUN_GPU_TESTS=1)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

RUN_GPU_TESTS = os.environ.get("RUN_GPU_TESTS") == "1"

if RUN_GPU_TESTS:
    ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external" / "tbg-ipt" / "src")]

    import cupy
    import numpy as np

    from dmft_ipt import solve
    from ipt import grid
    from ipt_gpu import GpuLattice, solve_gpu
    from lattice import Lattice
    from thf import SBhamiltonian, TERMS, mean_field_terms, sample_BZ_direct, symmetric_dm


@unittest.skipUnless(RUN_GPU_TESTS, "set RUN_GPU_TESTS=1 to run the CUDA numerical checks")
class GpuAccuracyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if cupy.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("RUN_GPU_TESTS=1 requires an available CUDA device")

    def assert_lattice_match(self, actual, reference, fields):
        for field in fields:
            with self.subTest(field=field):
                atol = 1e-12 if field in ("nu", "nf") else 1e-10 * np.max(np.abs(reference[field]))
                np.testing.assert_allclose(actual[field], reference[field], rtol=0, atol=atol, equal_nan=False)

    def compare_lattice(self, ks, weights, h0, hmf, nf, hk_extra=None):
        w = grid(102.0, 1.5)  # 137 points, partial final blocks on GPU and Numba
        sig = 3.5 + 12.0 / (w - 9.0 + 1.6j) - 0.29j
        inputs = (ks, weights, h0, w, 0.85)
        cpu = Lattice(*inputs, gamma_c=0.55, chunk=33)
        cpu.nproc = 1
        gpu = GpuLattice(*inputs, gamma_c=0.55, chunk=33, chunk_k=4)
        args = (1.75, sig, hmf, nf)
        cpu.backend = "numpy"
        numpy_reference = cpu.green_sum(*args, hk_extra=hk_extra)
        cpu.backend = "numba"
        fields = ("dm", "Gloc", "Gf", "nu", "nf")
        for full_c in (True, False):
            with self.subTest(full_c=full_c):
                reference = cpu.green_sum(*args, full_c=full_c, hk_extra=hk_extra)
                result = gpu.green_sum(*args, full_c=full_c, hk_extra=hk_extra)
                self.assert_lattice_match(result, reference, (*fields, "dmk"))
                if full_c:
                    self.assert_lattice_match(result, numpy_reference, fields)
                else:
                    self.assert_lattice_match(result, numpy_reference, ("dm", "Gf", "nu", "nf"))
                    np.testing.assert_array_equal(result["Gloc"][:, :8], 0)
                weighted_dm = np.einsum("k,kab->ab", weights / weights.sum(), result["dmk"])
                np.testing.assert_allclose(weighted_dm, result["dm"], rtol=0, atol=1e-12, equal_nan=False)

    def test_thf_hamiltonian(self):
        ks, weights = sample_BZ_direct(2)
        hmf = mean_field_terms(symmetric_dm(0.32), "up")
        self.compare_lattice(ks, weights, SBhamiltonian(), hmf, nf=0.54)

    def test_dense_hamiltonian_with_k_dependent_term(self):
        rng = np.random.default_rng(147)

        def hermitian(shape):
            entries = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            return (entries + entries.swapaxes(-1, -2).conj()) / 2

        ks = np.column_stack((np.arange(7), np.zeros(7)))
        weights = np.array([1., 5., 0.5, 2., 6., 0.1, 3.])
        h0k = 7 * hermitian((len(ks), 12, 12))
        hk_extra = 2 * hermitian(h0k.shape)

        def h0(kx, ky):
            return h0k[int(kx)]

        self.compare_lattice(ks, weights, h0, hermitian((12, 12)), nf=0.037, hk_extra=hk_extra)

    def test_density_tail(self):
        w = grid(40.0, 2.0)
        ks = np.zeros((1, 2))
        energies = np.linspace(-9, 10, 12)
        beta, mu, gc = 0.6, 1.8, 0.83
        lat = GpuLattice(ks, np.ones(1), lambda kx, ky: np.diag(energies), w, beta, gamma_c=gc, chunk=13)
        sig = np.full(w.shape, -0.9j)
        widths = np.array([gc] * 8 + [0.9] * 4)
        spectral = -np.imag(1 / (w[:, None] + mu - energies + 1j * widths)) / np.pi
        fermi = 0.5 * (1 - np.tanh(0.5 * beta * w))
        occupation = (fermi @ spectral) * (w[1] - w[0])
        occupation[:8] += gc / (np.pi * -w[0])
        expected_dm = np.diag(occupation)
        result = lat.green_sum(mu, sig, np.zeros((12, 12), dtype=complex), 0, full_c=False)
        np.testing.assert_allclose(result["dm"], expected_dm, rtol=0, atol=1e-12, equal_nan=False)
        np.testing.assert_allclose(result["dmk"], expected_dm[None], rtol=0, atol=1e-12, equal_nan=False)

    def test_seeded_solver(self):
        w = grid(200.0, 1.0)
        sig = 1.2 + 3 / (w - 6 + 2j) - 1.1j
        # A checkpoint without per-k densities also exercises their initialization with IPT_TERMS=vf.
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp) / "seed.npz"
            np.savez(seed, w=w, sig=sig, dm=symmetric_dm(0.20)["up"], mu=10.0)
            kwargs = dict(nu=0.35, sample_len=1, wmax=200.0, dw=1.0, gamma_c=1.3, mix=-1.0, maxit=2,
                          seed=seed, eta_s=0.25, rng_seed=19, verbose=False)
            with patch.dict(os.environ, IPT_BACKEND="numba", IPT_NPROC="1"):
                reference = solve(**kwargs)
                result = solve_gpu(**kwargs)
        self.assertEqual(result.keys(), reference.keys())
        self.assertEqual(len(result["hist"]), kwargs["maxit"])
        self.assertAlmostEqual(result["nu"], kwargs["nu"], delta=1e-4)
        for field in ("sig", "dm", "Gloc", "Gf", "hist", "mu", "nf", "nu", "dmk", "hF_max"):
            if field in reference:
                with self.subTest(field=field):
                    np.testing.assert_allclose(result[field], reference[field], rtol=1e-9, atol=2e-9, equal_nan=False)
        for field in ("w", "terms", "converged"):
            np.testing.assert_array_equal(result[field], reference[field])
        if "vf" in TERMS:
            self.assertGreater(result["hF_max"], 0)


if __name__ == "__main__":
    unittest.main()
