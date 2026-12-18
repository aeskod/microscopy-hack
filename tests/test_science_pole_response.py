import unittest

import numpy as np

from cascade_science.pole_response import PoleModel, detector, kernel, one_sided


class PoleResponseTests(unittest.TestCase):
    def test_detector_and_eom(self):
        np.testing.assert_array_equal(kernel(np.array([-1., 0., 1.])), [0., 0., 1.])
        x = np.arange(-10., 11.)/3
        z = 1j*np.array([1., 3.])
        for e in x:
            np.testing.assert_allclose(detector(z/(z-e)), [kernel(e), kernel(-e)], atol=1.e-13)
        q = PoleModel(3, .64)
        r = 48.
        s = q.add(r, .5)
        z = 1j*r*np.array([1., 3.])
        for eta in (0., .25):
            exact, interp, err = s.high(r, eta)
            ref = [s.at(w, eta) for w in z]
            self.assertLess(err, 1.e-11)
            self.assertLess(max(row[-1] for row in ref), 5.e-11)
            for j, target in enumerate((exact, interp)):
                direct = np.array([row[j] for row in ref])
                np.testing.assert_allclose(detector(z**3*(direct-s.c/z)), target, atol=5.e-11)

    def test_two_flavors(self):
        q = PoleModel(2, .39)
        base = q.add(0., 0.)
        first, second = base.predicted(1)
        self.assertAlmostEqual(sum(first), sum(second), 13)
        self.assertGreater(first[0]-second[0], .06)
        s = q.add(4096., .36)
        a, b, _ = s.high(4096., 0.)
        np.testing.assert_allclose((a-b)/.36, first-second, atol=.00020)

    def test_ph_and_derivative(self):
        u = PoleModel(3, .64)
        v = PoleModel(3, -.64, energy=-.65)
        w = u.add(256., .1)
        b = v.add(-256., .1, "fock")
        for x, y in zip(w.high(256., .25)[:2], b.high(256., .25)[:2], strict=True):
            np.testing.assert_allclose(x, y[::-1], atol=1.e-9)
        h = .01
        t = np.r_[0., h/np.array([8, 4, 2, 1])]
        val, err, _ = one_sided(2.+4.*t+8.*t**2-91*t**3, h)
        self.assertAlmostEqual(val, 4., 10)
        self.assertLess(err, 3.e-12)
        with self.assertRaises(ValueError):
            one_sided([0., 1., 2.], h)


if __name__ == "__main__":
    unittest.main()
