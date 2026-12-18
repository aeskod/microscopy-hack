import unittest

import numpy as np

from scripts.cnn_bench import CENTER, HALF, folds, spectrum
from scripts.cnn_report import metrics


class CNNChecks(unittest.TestCase):
    def test_groups(self):
        np.testing.assert_array_equal(np.sort(np.concatenate(folds(86))), np.arange(86))

    def test_support(self):
        gate = np.arange(-38, 39)
        sample = dict(bias=np.linspace(-75, 74.6, 188), gate=gate,
                      didv=np.tile(gate, (188, 1)))
        fixed = spectrum(sample)
        sample["gate"] = gate[3:-1]
        sample["didv"] = sample["didv"][:, 3:-1]
        np.testing.assert_array_equal(fixed, spectrum(sample))
        sample["bias"] *= 1.1
        with self.assertRaises(ValueError):
            spectrum(sample)

    def test_center_and_limits(self):
        y = np.stack([CENTER-HALF, CENTER+HALF])
        result = metrics(y, np.broadcast_to(CENTER, y.shape))
        np.testing.assert_allclose(result[:4], np.tile(HALF, (4, 1)))
        np.testing.assert_allclose(result[4:], 0)
        np.testing.assert_allclose(metrics(y, y)[-1], 0)
        np.testing.assert_allclose(metrics(y, 2*y-CENTER)[-1], 100)
