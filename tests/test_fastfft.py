"""Check the packed FP64 transforms against the original IPT update."""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

if os.getenv("RUN_GPU_TESTS") == "1":
    ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external/tbg-ipt/src")]
    import cupy as cp
    from ipt import fermi, sigma2
    from ipt_gpu.fastfft import FastFFT


@unittest.skipUnless(os.getenv("RUN_GPU_TESTS") == "1", "requires CUDA")
class FastFFTTests(unittest.TestCase):
    def test_graph_replay_matches_upstream(self):
        # Cover a tiny grid, the standard grid and the largest odd grid.
        for n in (3, 513, 2401, 4095):
            with self.subTest(n=n):
                self.check_grid(n)

    def check_grid(self, n):
        w = np.linspace(-300., 300., n)
        beta, U = 0.83, 58.
        stream = cp.cuda.Stream(non_blocking=True)
        center = slice(n-1, 2*n-1)
        with stream:
            fft = FastFFT(w, U)
            rho_device = cp.zeros(n, dtype=np.float64)
            f = cp.asarray(fermi(w, beta))
            stream.synchronize()
            stream.begin_capture()
            fft.execute(rho_device, f)
            graph = stream.end_capture()
            edges = np.zeros(n)
            edges[[0, -1]] = 1./(w[1]-w[0])
            for rho in (
                .63*.85/np.pi/(.85**2+(w-4.)**2)
                + .37*.17/np.pi/(.17**2+(w+11.)**2),
                edges,
            ):
                # Replay against the same device buffers with new spectra.
                rho_device.set(rho, stream=stream)
                graph.launch(stream)
                actual = fft.re[center].get() + 1j*fft.im[center].get()
                expected = sigma2(rho, w, beta, U, 8)
                np.testing.assert_allclose(actual, expected, atol=2.e-9, rtol=1.e-9)
                self.assertTrue(np.all(actual.imag <= 0.))
