import importlib
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
try:
    module = importlib.import_module("science_ipt_charge_transfer")
finally:
    sys.path.pop(0)


class ChargeTest(unittest.TestCase):
    def test_interval(self):
        a = [{"nf": .7, "se_nf": .01, "proj_error": .002},
             {"nf": .74, "se_nf": .005, "proj_error": .004}]
        np.testing.assert_allclose(module.interval(a), [.665, .762])

    def test_free_slope(self):
        z = np.zeros((2, 5, 3))
        y = z[0].copy()
        z[0, :, 0] = np.arange(5)
        z[1, 0, 0] = 2
        use = np.arange(5) != 2
        dist = module.distances(z, y, use)
        np.testing.assert_allclose(dist[0, 4:], 0., atol=1.e-12)
        self.assertGreater(dist[1, 4], 0.)
        self.assertGreater(dist[0, 3], 0.)

    def test_unobserved(self):
        rows = {("axis1", "A", j): [dict(mu_c=j, nf=.7, midpoint=.01, margin=0.)]
                for j in module.WINDOW}
        rows["axis1", "A", 29].append(dict(mu_c=0., nf=.79, midpoint=1., margin=-.01, start="1"))
        self.assertEqual(module.library(rows, ["A"], "axis1", "all", 0)["A"].shape, (2, 5, 3))
        self.assertFalse(module.library(rows, ["A"], "axis1", "all", 1))
        self.assertEqual(len(module.library(rows, ["A"], "axis1", "pairs", 0)["A"]), 1)


if __name__ == "__main__":
    unittest.main()
