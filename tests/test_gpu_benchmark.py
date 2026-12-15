"""Exercise the benchmark CLI without a CUDA runtime."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import benchmark_gpu


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.clock = 0
        self.delta = 2**-30
        self.stdout = io.StringIO()
        cupy = Mock(__version__="test")
        cupy.cuda.runtime.getDeviceProperties.return_value = {"name": b"test device"}
        modules = {
            "cupy": cupy,
            "dmft_ipt": SimpleNamespace(solve=self.solver("cpu")),
            "ipt_gpu": SimpleNamespace(solve_gpu=self.solver("gpu"),
                                       solve_hybrid=self.solver("hybrid"),
                                       solve_resident=self.solver("resident")),
            "thf": SimpleNamespace(TERMS={"lmf"}),
        }
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.dict(os.environ))
        self.enterContext(patch.object(sys, "path", sys.path.copy()))
        self.enterContext(patch.object(benchmark_gpu, "perf_counter", lambda: self.clock))
        self.enterContext(patch.object(benchmark_gpu.numba, "get_num_threads", return_value=8))
        self.enterContext(redirect_stdout(self.stdout))

    def solver(self, name):
        def solve(nu, *, maxit, **settings):
            self.calls.append((name, nu, maxit, settings))
            gpu = name in {"gpu", "resident"}
            self.clock += 2 if gpu else 4
            return dict(nu=nu, converged=True, hist=np.array([[1., self.delta if gpu else 0.]]))

        return solve

    def test_grouped_hybrid_runs_the_resident_solver(self):
        benchmark_gpu.main(["--baseline", "hybrid", "--order", "grouped", "--repeat", "11",
                            "--nu", ".2", "--seed", "checkpoint.npz", "--min-speedup", "2"])
        result = json.loads(self.stdout.getvalue())
        self.assertEqual(result["seconds"], {"hybrid": [4] * 11, "gpu": [2] * 11})
        self.assertEqual(result["median_seconds"], {"hybrid": 4, "gpu": 2})
        self.assertEqual(result["speedup"], 2)
        self.assertEqual(result["max_abs_error"]["hist"], self.delta)
        self.assertEqual(result["iterations"], 1)
        settings = dict(sample_len=6, dw=.25, seed=Path("checkpoint.npz"), mix=-1., rng_seed=1, verbose=False)
        self.assertEqual(self.calls, [(name, .2, limit, settings)
                                     for name in ("hybrid", "resident") for limit in [1] + [200]*11])

    def test_default_cpu_keeps_the_alternating_order_and_speedup_gate(self):
        with self.assertRaisesRegex(SystemExit, "Median speedup 2.00x below target 3x"):
            benchmark_gpu.main(["--repeat", "2", "--min-speedup", "3"])
        result = json.loads(self.stdout.getvalue())
        self.assertEqual(result["seconds"], {"cpu": [4, 4], "gpu": [2, 2]})
        self.assertEqual(result["settings"]["baseline"], "cpu")
        self.assertEqual(result["cpu_threads"], 8)
        self.assertEqual([(name, limit) for name, _, limit, _ in self.calls],
                         [("cpu", 1), ("cpu", 200), ("gpu", 1), ("gpu", 200), ("gpu", 200), ("cpu", 200)])

    def test_hybrid_fails_when_the_iteration_history_differs(self):
        self.delta = 1e-4
        with self.assertRaisesRegex(AssertionError, "hist"):
            benchmark_gpu.main(["--baseline", "hybrid", "--repeat", "1"])

    def test_mixed_requires_same_work_and_validates_observables(self):
        ref = dict(dm=np.eye(2), mu=1., Gloc=np.ones(4), sig=np.ones(4), hist=np.zeros((4, 10)))
        benchmark_gpu.compare_mixed(dict(ref), ref, {})
        for change in (dict(hist=ref["hist"][:-1]), dict(Gloc=np.ones(4)*1.01),
                       dict(sig=np.full(4, np.nan)), dict(mu=1.1)):
            with self.assertRaises(AssertionError):
                benchmark_gpu.compare_mixed(ref | change, ref, {})
