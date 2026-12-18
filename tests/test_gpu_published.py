"""Replay the first three points of an organizer cascade, including continuation."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from scripts.download_data import DATA

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.getenv("RUN_GPU_PUBLISHED") == "1", "requires CUDA and the local data snapshot")
class PublishedCascadeTest(unittest.TestCase):
    def test_lmf_sweep(self):
        data = Path(os.getenv("CASCADE_HUNTERS_DATA", DATA))
        source = data / "theory/ipt/th1.06_xi10_eps6.npz"
        with tempfile.TemporaryDirectory() as tmp, np.load(source) as ref:
            params = Path(tmp) / "parameters.json"
            params.write_text(str(ref["params_json"]), encoding="utf-8")
            dest = Path(tmp) / "sweep"
            env = {key: value for key, value in os.environ.items() if not key.startswith("IPT_")}
            env.update(IPT_TERMS="lmf", IPT_PARAMS=str(params))
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/simulate_gpu.py"), "sweep",
                 "--dir", str(dest), "--start", "0", "--stop", "0.2", "--step", "0.1",
                 "--T", str(float(ref["T_K"])), "--maxit", "200"],
                check=True, env=env,
            )
            for i in range(3):
                with np.load(dest / f"nu_{i / 10:+.2f}.npz") as point:
                    np.testing.assert_array_equal(point["w"], ref["w"])
                    g = point["Gloc"]
                    fields = {"A_f": -g[:, 8:].imag.sum(1) / np.pi,
                              "A_c": -g[:, :8].imag.sum(1) / np.pi, "sigma": point["sig"],
                              "mu": point["mu"], "nu": point["nu"], "n_f": point["nf"]}
                    for key, values in fields.items():
                        # The published spectra and self-energy were rounded to 32 bits.
                        tol = 1e-7 if key in ("A_f", "A_c", "sigma") else 1e-9
                        np.testing.assert_allclose(values, ref[key][i], rtol=tol, atol=1e-9,
                                                   equal_nan=False, err_msg=f"{key} at point {i}")
