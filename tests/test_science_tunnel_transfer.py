import unittest

import numpy as np
from scipy.integrate import quad

from cascade_science.tunnel_transfer import Band, gaussian_rows, profile


class TransferTest(unittest.TestCase):
    def test_integral(self):
        x = np.array([0., .11, .51, 1.])
        v = np.array([1., 3., -3., 0.])
        t = np.linspace(-.1, 1.1, 11)
        m, lost = gaussian_rows(x, t, .14)
        for center, y, omitted in zip(t, m@v, lost, strict=True):
            d = quad(lambda u: np.interp(u, x, v)*np.exp(-.5*((u-center)/.14)**2),
                     0., 1., points=x)[0]/(.14*np.sqrt(2*np.pi))
            self.assertAlmostEqual(y*(1-omitted), d)
        op, _ = gaussian_rows(x, x.reshape(2, 2), 0.)
        np.testing.assert_array_equal((op@v).ravel(), v)

    def test_gain_and_energy_response(self):
        rng = np.random.default_rng(2409)
        w = np.linspace(-28, 28, 113)
        b = Band.interval(w, 4., 28.)
        q = np.arange(2, 38)/10
        obs = np.exp(rng.normal(size=(36, len(w))))
        gate = rng.uniform(.1, 4., (36, 1))
        response = np.exp(-w**2/123.)
        x = b.transform(obs)
        np.testing.assert_allclose(x, b.transform(gate*obs), atol=1.e-13)
        for a in [.2, 1., 1.25]:
            y = b.transform(gate*response*obs**a)
            tr = np.arange(11)
            m, r, alpha, exact, free = profile(q, y, x[None], tr, 0)
            self.assertAlmostEqual(alpha[0], a)
            self.assertAlmostEqual(free[0], 0.)
            self.assertAlmostEqual(exact[0], np.sum((m+r[0]-y)[tr]**2))
            np.testing.assert_allclose(m+alpha[0]*r[0], y, atol=2.e-13)
        self.assertAlmostEqual(b.root@b.root, 1.)
        self.assertAlmostEqual(b.root[0]**2*48, .25)
        self.assertAlmostEqual((w[b.keep]**2)@b.root**2, np.trapezoid(w[w >= 4]**2, w[w >= 4])/24)
        data = obs[:, b.keep]
        np.testing.assert_allclose(b.arithmetic(x), b.root*data/(data@(b.root**2))[:, None])

    def test_refuse_sign(self):
        w = np.arange(-5, 6)
        with self.assertRaises(ValueError):
            Band.interval(w, 0., 5.).transform(np.c_[w, w].T)
        with self.assertRaises(ValueError):
            gaussian_rows(w, 6., 0.)
