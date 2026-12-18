"""Guarded FP64 filling search and per-filling mixing."""
import contextlib
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from scripts.gpu_batch import job_options
from scripts.simulate_gpu import parse_args

if os.getenv("RUN_GPU_TESTS") == "1":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root / "external/tbg-ipt/src")]
    import cupy as cp
    import dmft_ipt
    from ipt_gpu import resident


class GuardedOptions(unittest.TestCase):
    def test_guarded_point_defaults(self):
        args = ["simulate_gpu.py", "point", "0", "--out", "unused-guarded.npz", "--guarded"]
        with patch.object(sys, "argv", args):
            options = parse_args()
        self.assertTrue(options.guarded)
        self.assertEqual(options.maxit, 60)

    def test_opt_in(self):
        args = ["simulate_gpu.py", "sweep", "--dir", "unused-guarded-output"]
        with patch.object(sys, "argv", args):
            self.assertFalse(parse_args().guarded)
        with patch.object(sys, "argv", args + ["--guarded"]):
            self.assertTrue(parse_args().guarded)
        self.assertEqual(job_options(["--guarded"], "sweep"), ("--guarded",))
        for flags in [["--mixed"], ["--parallel"], ["--accelerated"], ["--hybrid"],
                      ["--adaptive", "cpu"], ["--eta_s", "1"], ["--maxit", "1025"]]:
            with self.subTest(flags=flags), patch.object(sys, "argv", args + ["--guarded"] + flags):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_args()


@unittest.skipUnless(os.getenv("RUN_GPU_TESTS") == "1", "requires CUDA")
class GuardedGPU(unittest.TestCase):
    def test_per_point_rng(self):
        state = dmft_ipt.rng.bit_generator.state
        opts = dict(guarded=True, mix=-1., maxit=12, verbose=False)
        first = resident.solve_resident(.2, **opts)
        resident.solve_resident(.1, **opts)
        second = resident.solve_resident(.2, **opts)
        self.assertEqual(dmft_ipt.rng.bit_generator.state, state)
        np.testing.assert_array_equal(first["hist"], second["hist"])
        self.assertTrue(np.all(abs(first["hist"][:, 9]-.2) < 1e-4))
        self.assertLess(abs(first["nu"]-.2), 1e-4)
        retry = resident.solve_resident(.2, rng_seed=1001, **opts)
        self.assertFalse(np.array_equal(first["hist"], retry["hist"]))

    def test_bracket_and_failure(self):
        advance = resident._kernels(cp.cuda.Device().id, False, True)["guarded_advance"]
        for slope in (1., -1., 0.):
            # Synthetic filling function with the root on either side, or no root.
            state = np.zeros(resident._HEADER)
            state[8] = 1e-4
            run = cp.asarray(state)
            bracket = cp.empty(5, dtype="d")
            for _ in range(80):
                value = slope * state[0] - .31
                partial = cp.asarray([(value + 12.) / 8.])
                advance((1,), (256,), (run, partial, np.int32(1), np.float64(0.),
                                       bracket, np.int32(80)))
                state = run.get()
                if state[11]:
                    break
            if slope:
                self.assertEqual(state[11], 1.)
                self.assertLess(abs(state[12]), 1e-4)
                self.assertAlmostEqual(state[0], .31/slope, places=4)
            else:
                self.assertEqual(state[11], 2.)
                self.assertEqual(state[16], 4.)
                self.assertEqual(state[14], 0.)
