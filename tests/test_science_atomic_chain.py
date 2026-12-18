import unittest
from fractions import Fraction
from math import comb, log

import numpy as np

from cascade_science.atomic_chain import Chain
from cascade_science.ipt_reference import atom, atomic_inverse


def exact_atom(u, mu, x, y):
    """Dyadic Gibbs weights at beta=ln 2; integer U/2, mu, x, y."""
    charges = range(-4, 5)
    p = [comb(8, j)*Fraction(2)**(q*mu-q*q*(u//2)) for j, q in enumerate(charges)]
    w = [((8-j)*p[j]+(j+1)*p[j+1])/(8*sum(p)) for j in range(8)]
    e = [u*(j-4)+u//2-mu for j in range(8)]
    mean = sum(a*b for a, b in zip(w, e, strict=True))
    variance = sum(a*(b-mean)**2 for a, b in zip(w, e, strict=True))
    r = sum(a*(x-b)/((x-b)**2+y*y) for a, b in zip(w, e, strict=True))
    i = -sum(a*y/((x-b)**2+y*y) for a, b in zip(w, e, strict=True))
    d = r*r+i*i
    re, im = x-mean-r/d, y+i/d
    k = variance/(re*re+im*im)
    return complex(k*re, -k*im)


class AtomicChainTests(unittest.TestCase):
    def test_saturation_and_shell_thresholds(self):
        for mu in (-350, -220, -203, -145, -29, 0, 29, 145, 203, 220, 232, 350, 1600):
            g = Chain.build(log(2.), 58, mu)
            for x, y in [(-3, 1), (0, 2), (203-mu, 1)]:
                val = exact_atom(58, mu, x, y)
                np.testing.assert_allclose(g.inverse(complex(x, y)), val, rtol=1.e-11, atol=2.e-10)

    def test_three_constructions(self):
        z = np.linspace(-220., 220., 321)+.75j
        for n in (2, 3, 4, 8, 10):
            for beta, mu in [(.1, 17.), (.5, -27.), (1., 85.), (1.9, 230.)]:
                g = Chain.build(beta, 58., mu, n)
                e, w = atom(beta, 58., mu, n)
                exact = (1/(z[:, None]-e))@np.exp(w)
                np.testing.assert_allclose(g.green(z), exact, rtol=1.e-10, atol=2.e-12)
                other = atomic_inverse(z, beta, 58., mu, n)
                np.testing.assert_allclose(g.inverse(z), other, rtol=1.e-10, atol=2.e-9)
                self.assertLessEqual(g.bath(z).imag.max(), 0.)
                self.assertGreaterEqual(g.correction(z, 0., .25).imag.min(), 0.)
                np.testing.assert_allclose(g.drift(z, .25), g.bath(z+.25j)-g.bath(z),
                                           atol=2.e-11, rtol=5.e-11)
                if n == 2:
                    self.assertEqual(0., g.bath_mass)
                    np.testing.assert_array_equal(g.correction(z, 0., 0.), g.correction(z, 0., 3.))

    def test_bound_and_asymptotics(self):
        g = Chain.build(.1, 58., 29.)
        for eta in [.002, .25, 2.]:
            for h in [.1, 1., 1000., 1.e8]:
                z = np.array([-60., 0., 45.])+1j*h
                d = g.drift(z, eta)
                self.assertLessEqual(np.max(abs(d)), g.bath_mass*eta/(h*(h+eta))*(1+1e-12))
                if h > 1.e7:
                    np.testing.assert_allclose(z*z*d, -1j*eta*g.bath_mass, rtol=5.e-6)
        with self.assertRaises(ValueError):
            g.correction(1j, 1., -1.)
        with self.assertRaises(ValueError):
            Chain.build(1., 50., 0., 14)


if __name__ == "__main__":
    unittest.main()
