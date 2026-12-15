"""Check the optimized impurity update against the pinned CPU implementation."""

from importlib import util
from pathlib import Path
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external" / "tbg-ipt" / "src")]

from dmft_ipt import NF, U, _ipt_consistent
from ipt import grid

try:
    from ipt_gpu.impurity import make_ipt
except ModuleNotFoundError as exc:
    if exc.name != "cupy":
        raise
    # Test the CPU module alone on systems without CUDA Python bindings.
    spec = util.spec_from_file_location("ipt_gpu.impurity", ROOT / "src/ipt_gpu/impurity.py")
    impurity = util.module_from_spec(spec)
    sys.modules[spec.name] = impurity
    spec.loader.exec_module(impurity)
    make_ipt = impurity.make_ipt


class ImpurityTest(unittest.TestCase):
    def compare(self, step, *args):
        actual, info = step(*args)
        expected, reference_info = _ipt_consistent(*args)
        self.assertEqual(info.keys(), reference_info.keys())
        for key in info:
            self.assertAlmostEqual(info[key], reference_info[key], delta=1e-10, msg=key)
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-10, equal_nan=False)

    def test_self_energy(self):
        beta = 1.0
        for dw in (0.25, 1.3):
            w = grid(300.0, dw)
            step = make_ipt(w, beta, U, NF)
            sig = 3.5 + 12.0 / (w - 9.0 + 1.6j) - 0.29j
            base = w + 38.0 / (-w + 8.5 - 1.5j) + 0.95j
            # Include the interpolated and saturated atomic regimes, plus smoothing.
            sat_mu = U * (NF - 1) / 2 + 45 / beta
            for mu, n_weiss, n_target, eta_s in (
                (19.32, 0.56, 0.58, 0.0),
                (-75.0, 0.36, 0.42, 0.05),
                (sat_mu, 0.95, 0.97, 0.15),
                (-sat_mu, 0.05, 0.08, 0.0),
            ):
                with self.subTest(dw=dw, mu=mu):
                    Gf = 1 / (base + mu - U * (n_weiss - 0.5) * (NF - 1) - sig)
                    self.compare(step, Gf, sig, mu, n_weiss, n_target, w, beta, dw, eta_s)

    def test_bracket_selection_and_failure(self):
        w = grid(300.0, 0.25)
        step = make_ipt(w, 1.0, U, NF)
        # Two narrow peaks yield two crossings on the same side of zero.
        base = w.astype(complex) + 0.013
        base[np.searchsorted(w, [-50, 50])] = [-7 + 0.5j, 7 + 0.5j]
        Gf = 1 / base
        sig = np.zeros_like(Gf)
        self.compare(step, Gf, sig, 0.0, 0.5, 0.68, w, 1.0, 0.25)
        with self.assertRaisesRegex(ValueError, "mu~ not bracketed"):
            step(Gf, sig, 0.0, 0.5, 1.01, w, 1.0, 0.25)


if __name__ == "__main__":
    unittest.main()
