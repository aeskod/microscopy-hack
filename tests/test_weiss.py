"""Compare the device Weiss-field solve with the pinned SciPy reference."""

from importlib import util
import os
from pathlib import Path
import sys
import unittest

import numpy as np

if os.getenv("RUN_GPU_TESTS") == "1":
    import cupy as cp

    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "external/tbg-ipt/src"))
    from ipt import fermi, fix_mutilde, occupation


@unittest.skipUnless(os.getenv("RUN_GPU_TESTS") == "1", "requires CUDA")
class WeissTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = ROOT / "src/ipt_gpu"
        code = "\n".join((source / name).read_text() for name in ("symmetric.cu", "weiss.cu"))
        cls.module = cp.RawModule(code=code, options=("--std=c++17",))
        spec = util.spec_from_file_location("weiss", source / "weiss.py")
        cls.weiss_module = util.module_from_spec(spec)
        spec.loader.exec_module(cls.weiss_module)
        cls.kernels = {name: cls.module.get_function(name) for name in cls.weiss_module.kernel_names}

    def solve(self, w, base, beta, target):
        halves = 0.5 * np.diff(w)
        weights = np.r_[halves, 0.0] + np.r_[0.0, halves]
        xs = np.linspace(-0.8 * w[-1], 0.8 * w[-1], 161)
        args = tuple(map(cp.asarray, (base, weights, weights * fermi(w, beta), xs)))
        buf = cp.full(164, -123.0)
        state = cp.asarray([target, 91.0, 92.0, 93.0])
        rho = cp.full(len(w) + 3, -456.0)
        self.weiss_module.Weiss(self.kernels, (*args, np.int32(len(w)), buf), state, rho).record()
        actual_buf, actual_rho = buf.get(), rho.get()
        np.testing.assert_array_equal(actual_buf[161:], -123.0)
        np.testing.assert_array_equal(actual_rho[len(w):], -456.0)
        actual_state = state.get()
        self.assertEqual(actual_state[0], target)
        return actual_state, actual_rho[:len(w)], actual_buf[:161], xs

    @staticmethod
    def reference_rho(base, shift):
        return np.maximum(-np.imag(1.0 / (base + shift)) / np.pi, 0.0)

    def compare(self, w, base, beta, target):
        state, rho, scan, xs = self.solve(w, base, beta, target)
        expected_scan = []
        for shift in xs:
            sample = self.reference_rho(base, shift)
            expected_scan.append(occupation(sample, w, beta) / max(np.trapezoid(sample, w), 1e-12))
        expected = fix_mutilde(base, w, beta, target)
        expected_rho = self.reference_rho(base, expected)
        self.assertEqual(state[3], 0.0)
        self.assertAlmostEqual(state[1], expected, delta=1e-7)
        tested_shifts = scan != -123.0
        np.testing.assert_allclose(scan[tested_shifts], np.asarray(expected_scan)[tested_shifts],
                                   atol=2e-15, rtol=2e-13, equal_nan=False)
        np.testing.assert_allclose(rho, self.reference_rho(base, state[1]), atol=1e-300,
                                   rtol=2e-13, equal_nan=False)
        self.assertAlmostEqual(state[2], occupation(expected_rho, w, beta) / np.trapezoid(expected_rho, w),
                               delta=1e-9)
        return state, scan, xs

    def test_partial_blocks_and_large_grid(self):
        for size in (17, 513, 2401, 4097):
            with self.subTest(size=size):
                w = np.linspace(-300.0, 300.0, size)
                base = w + 38.0 / (-w + 8.5 - 1.5j) + 0.95j
                base[::73] -= 1.1j
                self.compare(w, base, 1.0, 0.58)

    def test_nonmonotonic_tied_intervals(self):
        w = np.linspace(-100.0, 100.0, 801)
        base = w.astype(complex) + 0.137
        # The narrow occupied peak dominates only near +0.5. The two roots
        # have left scan endpoints -2 and +2, so the first interval wins.
        base[np.searchsorted(w, [-50, 50])] = [-0.5 + 0.5j, -0.5 + 3.0j]
        target = 0.34
        state, scan, xs = self.compare(w, base, 1.0, target)
        near = scan != -123.0
        self.assertEqual(np.count_nonzero(near), 20)
        crossings = np.flatnonzero(near[:-1] & near[1:] &
                                   (np.sign(scan[:-1] - target) != np.sign(scan[1:] - target)))
        np.testing.assert_array_equal(xs[crossings], [-2.0, 2.0])
        self.assertGreater(state[1], -2.0)
        self.assertLess(state[1], -1.0)

    def test_exact_scan_endpoint(self):
        w = np.linspace(-100.0, 100.0, 801)
        base = w.astype(complex) + 0.137
        base[np.searchsorted(w, [-50, 50])] = [-2.0 + 0.5j, 2.0 + 0.5j]
        state, _, _ = self.compare(w, base, 1.0, 0.5)
        self.assertEqual(state[1], 0.0)

    def test_spectral_floor_applies_only_to_search(self):
        w = np.linspace(-10.0, 10.0, 33)
        base = np.full(w.shape, 30.0 + 0.0j)
        base[[8, 24]] += 3e-13j
        beta = 2.0
        target = occupation(self.reference_rho(base, 0.23), w, beta) / 1e-12
        state, _, _ = self.compare(w, base, beta, target)
        self.assertAlmostEqual(state[2], 0.5, delta=1e-12)
        self.assertLess(target, 0.01)

    def test_far_bracket(self):
        w = np.linspace(-300.0, 300.0, 2401)
        state, scan, _ = self.compare(w, w + 105.0 + 0.95j, 1.0, 0.5)
        self.assertLess(state[1], -100.0)
        self.assertTrue(np.all(scan != -123.0))

    def test_failure_status(self):
        w = np.linspace(-100.0, 100.0, 801)
        base = w + 0.95j
        with self.assertRaisesRegex(ValueError, "mu~ not bracketed"):
            fix_mutilde(base, w, 1.0, 1.01)
        state, rho, _, _ = self.solve(w, base, 1.0, 1.01)
        self.assertEqual(state[3], 1.0)
        self.assertTrue(np.isnan(state[1:3]).all())
        np.testing.assert_array_equal(rho, -456.0)

        base[257] = complex(np.nan, 1.0)
        state, rho, _, _ = self.solve(w, base, 1.0, 0.5)
        self.assertEqual(state[3], 2.0)
        self.assertTrue(np.isnan(state[1:3]).all())
        np.testing.assert_array_equal(rho, -456.0)


if __name__ == "__main__":
    unittest.main()
