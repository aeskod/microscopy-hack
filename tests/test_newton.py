"""Validate the staged Weiss scan across near, middle, and far brackets."""

import os
from pathlib import Path
import sys
import unittest

import numpy as np


if os.getenv("RUN_GPU_TESTS") == "1":
    import cupy as cp

    ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external/tbg-ipt/src")]
    from ipt import fermi
    from ipt_gpu.newton import StagedWeiss, kernel_names
    from ipt_gpu.weiss import Weiss


@unittest.skipUnless(os.getenv("RUN_GPU_TESTS") == "1", "requires CUDA")
class StagedWeissTests(unittest.TestCase):
    def test_graph_replay_preserves_reference_scan_and_spectral_density(self):
        source = ROOT / "src/ipt_gpu"
        code = "\n".join((source / name).read_text()
                         for name in ("symmetric.cu", "weiss.cu", "newton.cu"))
        module = cp.RawModule(code=code, options=("--std=c++17",))
        kernels = {name: module.get_function(name) for name in kernel_names}
        w = np.linspace(-300., 300., 2401)
        halves = .5*np.diff(w)
        weights = np.r_[halves, 0.] + np.r_[0., halves]
        xs = np.linspace(-.8*w[-1], .8*w[-1], 161)
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            base = cp.empty(w.size, dtype=cp.complex128)
            grid = tuple(map(cp.asarray, (weights, weights*fermi(w, 1.), xs)))
            p = cp.empty(4, dtype=cp.float64)
            rho = cp.empty(w.size + 3, dtype=cp.float64)
            values = cp.empty(164, dtype=cp.float64)
            scan = (base, *grid, np.int32(w.size), values)
            solvers = [Weiss(kernels, scan, p, rho), StagedWeiss(kernels, scan, p, rho)]
            stream.synchronize()
            graphs = []
            for solver in solvers:
                stream.begin_capture()
                solver.record()
                graphs.append(stream.end_capture())

            fixtures = [
                (.3, .58, 20),
                (45., .58, 50),
                (-55., .58, 50),
                (105., .58, 161),
                (.3, 1.01, 161),
                (.3, np.nan, 0),
                (0., .55, 20),
            ]
            for center, target, staged_count in fixtures:
                with self.subTest(center=center, target=target):
                    base.set(w + center + .95j)
                    results = []
                    for graph in graphs:
                        p.set(np.array([target, np.nan, np.nan, -2.]))
                        rho.fill(-456.)
                        values.fill(-123.)
                        graph.launch(stream)
                        results.append((p.get(), rho.get(), values.get()))
                    expected, actual = results
                    np.testing.assert_array_equal(actual[0], expected[0])
                    np.testing.assert_array_equal(actual[1], expected[1])
                    self.assertEqual(np.count_nonzero(actual[2][:161] != -123.), staged_count)
                    np.testing.assert_array_equal(actual[2][161:], -123.)
                    np.testing.assert_array_equal(actual[1][w.size:], -456.)
                    if staged_count:
                        tested = actual[2] != -123.
                        np.testing.assert_array_equal(actual[2][tested], expected[2][tested])
