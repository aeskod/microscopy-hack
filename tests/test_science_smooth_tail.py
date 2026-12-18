import unittest

import numpy as np

from cascade_science.atomic_chain import Chain
from cascade_science.smooth_tail import Bath, DoubleIntegral, weighted_triple


class SmoothTailTests(unittest.TestCase):
    def test_weighted_fft(self):
        rng = np.random.default_rng(81471)
        for n in (5, 21, 65):
            x = np.linspace(-4., 4., n)
            a, b = rng.uniform(0., 1., (2, n))/n
            e, w = weighted_triple(x, a, b)
            p = np.convolve(np.convolve(a, a), b[::-1])+np.convolve(np.convolve(b, b), a[::-1])
            np.testing.assert_allclose(w, p, atol=1.e-14, rtol=0)
            np.testing.assert_allclose(e, np.linspace(-12., 12., 3*n-2))

    def test_two_independent_constructions(self):
        bath = Bath()
        trial = bath.sample(512., .03125)
        pair = DoubleIntegral(bath, 24)
        self.assertAlmostEqual(trial.n, pair.n, 8)
        for z in (1j, 2.+2j):
            value = (1/(z-trial.energy))@trial.weights
            self.assertLess(abs(pair.transform(z)-value), 1.e-8)
            other = z**4*(pair.transform(z)-1/z-pair.a/z**2-pair.b/z**3)
            self.assertLess(abs(pair.transform(z, residual=True)-other), 2.e-11)

    def test_subtraction_free_remainder(self):
        bath = Bath()
        trial = bath.sample(256., .0625)
        for n in [2, 8]:
            atom = Chain.build(bath.beta, 1., 1.36, n)
            for eta in (0., .25):
                z = 2j
                p = (1/(z-trial.energy))@trial.weights
                value = p/(1+atom.correction(z, bath.m, eta)*p)
                d = atom.diagonal[1]+bath.m
                a = trial.energy@trial.weights
                b = trial.energy**2@trial.weights
                direct = z**4*(value-1/z-(a+d)/z**2-(b+2*d*a+d*d+atom.bath_mass)/z**3)
                self.assertLess(abs(trial.abel(z.imag, atom, eta)-direct), 2.e-11)

    def test_infinite_range_asymmetry(self):
        eta = .25
        for m in [0., .55, -.55]:
            bath = Bath(m=m)
            q = DoubleIntegral(bath, 16)
            atom = Chain.build(bath.beta, 1., np.sign(m)*1.36)
            a, b = [q.abel(y, atom, eta) for y in (2.**23, 2.**24)]
            c = [bath.strength*bath.gamma*(1+1/n)+eta*atom.bath_mass for n in [q.n, 1-q.n]]
            self.assertAlmostEqual(np.pi*(b-a).real/np.log(2), c[0]-c[1], 5)
            self.assertAlmostEqual(-a.imag, sum(c)/2, 4)
        with self.assertRaises(ValueError):
            DoubleIntegral(bath, 59)


if __name__ == "__main__":
    unittest.main()
