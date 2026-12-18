import unittest

import numpy as np

from cascade_science.cascade_signal import compare, describe, edges, events, match


class TestCascadeSignal(unittest.TestCase):
    def setUp(self):
        self.w = np.arange(-144, 145)/4
        self.nu = np.arange(39)/10
        self.ok = np.ones(39, bool)

    def line(self, pos, width=1.65):
        return np.exp(-.5*((self.w-pos[:, None])/width)**2)

    def test_drift_and_step(self):
        smooth = 3.-self.nu
        a = describe(self.w, self.line(smooth))
        b = describe(self.w, self.line(smooth+8.*(self.nu > 1.8)))
        self.assertEqual(events(a, self.ok, "edge", 1)[0].sum(), 0)
        hit, mask = events(b, self.ok, "edge", 2.)
        self.assertEqual(np.flatnonzero(hit).tolist(), [18])
        self.assertEqual(mask.sum(), 34)
        self.assertAlmostEqual(compare(a, b)["transport"][-1], 8., 10)
        self.assertAlmostEqual(a.width[0], b.width[-1], 2)
        self.ok[17] = False
        hit, mask = events(b, self.ok, "edge", 2.)
        self.assertFalse(hit.any())
        self.assertFalse(mask[18])

    def test_exchange_and_amplitudes(self):
        left = self.line(-6.+0*self.nu)
        right = self.line(6.+0*self.nu)
        for v in [self.nu/4, self.nu**2/16]:
            y = v[:, None]
            a = describe(self.w, (left*y+right*(1-y))*(1+self.nu[:, None]))
            self.assertLess(np.nanmax(a.excess), 1.e-10)
        b = describe(self.w, np.where(self.nu[:, None] < 2.1, left, right))
        self.assertAlmostEqual(b.excess[20], 12., 10)
        self.assertEqual(np.flatnonzero(events(b, self.ok, "edge", 1.)[0]).tolist(), [20])

    def test_center(self):
        s = self.line(self.nu*0)
        s[20] = self.line(np.array([8.]))[0]
        d = describe(self.w, s)
        self.assertEqual(np.flatnonzero(events(d, self.ok, "center", .025)[0]).tolist(), [20])
        s[19] *= np.nan
        self.assertFalse(events(describe(self.w, s), self.ok, "center", .025)[0].any())

    def test_match(self):
        self.assertEqual(match([1, 2], [2]), ((2, 2),))
        self.assertEqual(match([1, 2], [2, 3]), ((1, 2), (2, 3)))
        self.assertEqual(match([], [1]), ())
        self.assertEqual(match([2, 5], [0, 8], 2), ((2, 0),))

    def test_neighbors(self):
        p = np.array([[1., 4, .7], [1.02, 4, .7], [1.02, 4, .8], [1.02, 6, .7]])
        self.assertEqual(edges(p), {("theta", .02): [(0, 1)], ("eps", 2.): [(1, 3)],
                                    ("w0w1", .1): [(1, 2)]})

    def test_constant_and_bad_values(self):
        s = np.ones((39, len(self.w)))
        a = describe(self.w, s)
        np.testing.assert_allclose(a.width, 57.6)
        np.testing.assert_allclose(a.central, 2/36)
        s[2, 70] = np.nan
        with self.assertRaises(ValueError):
            describe(self.w, s)
