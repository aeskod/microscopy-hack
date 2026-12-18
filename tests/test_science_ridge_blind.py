import unittest

import numpy as np
from scipy.signal import fftconvolve

from scripts.science_ipt_ridge_blind import (
    DW, ENERGY, Peak, events, follow, local_peaks, stm_kernel,
)


def peak(energy, strength=1.):
    return Peak(energy, strength, 4., strength)


class TestRidgeBlind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel, cls.resolution = stm_kernel()

    def analyze(self, rows):
        tracks = follow(rows, self.resolution)
        return tracks, events(rows, tracks, 36., self.resolution)

    def test_kernel_and_extraction_after_stm(self):
        np.testing.assert_allclose(self.kernel, self.kernel[::-1], atol=1e-15)
        self.assertAlmostEqual(self.kernel.sum(), 1.)
        self.assertTrue(3.5 < self.resolution < 4.5)
        spec = np.exp(-.5*((ENERGY + 9.3)/1.5)**2) + .7*np.exp(-.5*((ENERGY-8.5)/2.)**2)
        broadened = fftconvolve(spec, self.kernel, mode="same")
        peaks = local_peaks(broadened, 36., self.resolution)
        self.assertEqual(len(peaks), 2)
        np.testing.assert_allclose([p.energy for p in peaks], [-9.3, 8.5], atol=DW)
        self.assertGreater(peaks[1].width, peaks[0].width)
        merged = fftconvolve(np.exp(-.5*((ENERGY-1)/.4)**2) + np.exp(-.5*((ENERGY+1)/.4)**2),
                             self.kernel, mode="same")
        self.assertEqual(len(local_peaks(merged, 36., self.resolution)), 1)

    def test_smooth_drift_faster_than_resolution(self):
        rows = [[peak(x)] for x in (-20., -16., -12., -7.5, -2.5, 2.5, 7.5, 12.5)]
        tracks, (_, marks) = self.analyze(rows)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(marks, [])

    def test_fast_exchange_separate_from_drift(self):
        ks = ((3., 1.), (3., 1.), (1., 3.), (1., 3.))
        rows = [[peak(-9.+.2*i, l), peak(8.+.2*i, r)] for i, (l, r) in enumerate(ks)]
        tracks, (_, marks) = self.analyze(rows)
        self.assertEqual(len(tracks), 2)
        self.assertEqual([(m["edge"], m["kind"]) for m in marks], [(1, "exchange"), (1, "height_switch")])
        rows[1] = [peak(-8.8, 1.), peak(8.2, 3.)]
        rows[2] = [peak(-8.6, 3.), peak(8.4, 1.)]
        self.assertEqual(self.analyze(rows)[1][1], [])

    def test_single_peak_gap_is_allowed_unknown_row_is_not(self):
        base = [[peak(0.), peak(-12.)], [peak(0.), peak(-11.)], [peak(0.)],
                [peak(0.), peak(-9.)], [peak(0.), peak(-8.)]]
        tracks, (support, marks) = self.analyze(base)
        self.assertEqual(len(tracks), 2)
        self.assertEqual(support, {1, 2})
        self.assertEqual(marks, [])
        base[2] = None
        tracks, (support, marks) = self.analyze(base)
        self.assertEqual(len(tracks), 4)
        self.assertEqual(support, set())
        self.assertEqual(marks, [])

    def test_persistent_birth_and_death(self):
        rows = [[peak(0.), peak(-15.)], [peak(0.), peak(-15.)],
                [peak(0.), peak(15.)], [peak(0.), peak(15.)]]
        _, (_, marks) = self.analyze(rows)
        self.assertEqual({(m["edge"], m["kind"]) for m in marks}, {(1, "birth"), (1, "death")})

    def test_fast_motion_and_censored_window_exit(self):
        rows = [[peak(x)] for x in (0., .5, 5., 5.5)]
        tracks, (_, marks) = self.analyze(rows)
        self.assertEqual(len(tracks), 1)
        self.assertEqual([(m["edge"], m["kind"]) for m in marks], [(1, "rapid")])
        rows = [[peak(x)] for x in (29., 32., 35., 38., 41.)]
        self.assertEqual(self.analyze(rows)[1][1], [])


if __name__ == "__main__":
    unittest.main()
