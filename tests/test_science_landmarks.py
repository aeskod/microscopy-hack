import unittest

import numpy as np

from cascade_science.landmarks import Landmarks


class LandmarkTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(2, 38)/10
        self.w = np.arange(-56, 57)/2
        self.z = np.broadcast_to(1.+np.exp(-self.w**2), (len(self.x), len(self.w))).copy()

    def test_trapezoid_and_hole(self):
        r = Landmarks.measure(self.x, self.w, self.z)
        f = r.region(1, r.valid, 2.8)
        self.assertEqual(f["pin_main"], 1.)
        self.assertTrue(f["complete"])
        self.assertIsNone(f["reset"])
        q = r.region(1, self.x != 1, 2.8)
        self.assertAlmostEqual(q["pin_main"], .8)
        self.assertEqual((q["steps"], q["jets"]), (8, 6))
        self.assertFalse(q["complete"])

    def test_discontinuous_move(self):
        center = np.where(self.x < 2., -7, 7)[:, None]
        q = Landmarks.measure(self.x, self.w, np.exp(-.3*(self.w-center)**2))
        r = q.region(2, q.valid, 2.8)
        self.assertAlmostEqual(r["reset"], 1.95)
        self.assertAlmostEqual(r["amplitude"], 14., places=9)
        self.assertEqual(r["pin_highest"], 0.)

    def test_no_stitching(self):
        self.z[self.x == 1.] = np.nan
        q = Landmarks.measure(self.x, self.w, self.z)
        with self.assertRaises(ValueError):
            q.region(1, np.ones_like(self.x, bool), 3.)
        self.assertIsNone(q.region(1, self.x > 2, 3.)["pin_main"])

    def test_threshold(self):
        center = 2.
        q = Landmarks.measure(self.x, self.w,
                              np.broadcast_to(.3+np.exp(-(self.w-center)**2), self.z.shape))
        r = q.region(3, q.valid, 3.)
        self.assertEqual(r["pin_main"], 0.)
        self.assertEqual(r["pin_outer"], 1.)


if __name__ == "__main__":
    unittest.main()
