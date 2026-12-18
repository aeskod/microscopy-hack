"""The independent control requires a complete, converged and consistent sweep."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.match_offgrid_sweep import load_sweep


class SweepTests(unittest.TestCase):
    def test_missing_or_failed_points_are_not_silently_interpolated(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaisesRegex(ValueError, "41 fillings"):
                load_sweep(path)
            for i in range(41):
                np.savez(path / f"nu_+{i/10:.2f}.npz", converged=False)
            with self.assertRaisesRegex(ValueError, "unconverged"):
                load_sweep(path)
