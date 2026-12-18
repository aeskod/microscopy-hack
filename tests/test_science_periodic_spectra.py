import unittest

import numpy as np

from cascade_science.periodic_spectra import (
    baselines, basis, blocks, coefficients, forecasts, harmonic_match, losses, normalized,
)


class TestPeriodicSpectra(unittest.TestCase):
    def setUp(self):
        self.nu = np.arange(2, 38)/10
        self.rng = np.random.default_rng(1612)
        self.y = self.rng.normal(size=(36, 12))
        self.x = self.rng.normal(size=(4, 36, 12))

    def test_operator(self):
        v = np.linspace(-1, 1, 11)
        y = 1.25+v
        z = normalized(np.stack([y, y*3]), v)
        np.testing.assert_allclose(z[0], z[1])
        self.assertAlmostEqual(np.linalg.norm(z[0])**2, np.trapezoid((y/1.25)**2, v)/2)
        with self.assertRaises(ValueError):
            normalized(-y, v)
        with self.assertRaises(ValueError):
            normalized(y, -v)

    def test_no_contamination(self):
        mask = np.zeros(36, int)
        for tr, test in blocks(36):
            mask[test] += 1
            self.assertGreater(abs(tr[:, None]-test).min(), 2)
            blind = np.full_like(self.y, np.nan)
            blind[tr] = self.y[tr]
            given = baselines(self.nu, self.y, tr)
            for key, v in baselines(self.nu, blind, tr).items():
                np.testing.assert_allclose(v, given[key])
            seen = forecasts(self.nu, self.y, self.x, tr)
            for key, z in forecasts(self.nu, blind, self.x, tr).items():
                np.testing.assert_allclose(z.prediction, seen[key].prediction)
                np.testing.assert_allclose(z.score, seen[key].score)
        np.testing.assert_array_equal(mask, 1)

    def test_simultaneous_fit(self):
        # Check the projection formula against a single dense multivariate least squares solve.
        tr, test = list(blocks(36))[2]
        d = np.kron(basis(self.nu), np.eye(self.y.shape[1]))
        for sign in (-1., 1.):
            y = self.y+sign*.61*self.x[0]
            z = forecasts(self.nu, y, self.x, tr)["addition"]
            a = np.c_[d, self.x[0].ravel()]
            use = np.isin(np.arange(36), tr).repeat(y.shape[1])
            fit = np.linalg.lstsq(a[use], y.ravel()[use], rcond=None)[0]
            if fit[-1] < 0:
                fit = np.r_[np.linalg.lstsq(d[use], y.ravel()[use], rcond=None)[0], 0.]
            self.assertAlmostEqual(fit[-1], z.gain[0])
            np.testing.assert_allclose((a@fit).reshape(y.shape)[test], z.prediction[0, test],
                                       atol=1.e-12)

    def test_known_harmonic(self):
        b = basis(self.nu)@self.rng.normal(size=(3, 12))
        amp = self.rng.normal(size=12)
        x = b+np.cos(2*np.pi*self.nu)[:, None]*amp
        y = b+2*np.cos(2*np.pi*(self.nu-.125))[:, None]*amp
        result = harmonic_match(coefficients(y, self.nu), coefficients(x, self.nu))
        self.assertAlmostEqual(result["cosine"], np.sqrt(.5))
        self.assertAlmostEqual(result["rotated"], 1.)
        self.assertAlmostEqual(result["phase_lag"], .125)
        self.assertAlmostEqual(result["amplitude"]*2, result["data_amplitude"])
        self.assertAlmostEqual(np.linalg.norm(coefficients(b, self.nu)), 0.)
        with self.assertRaises(ValueError):
            coefficients(self.y, np.arange(36))

    def test_zero_gain_and_missing_points(self):
        tr, _ = next(blocks(36))
        z = forecasts(self.nu, -self.x[2], self.x, tr)["addition"]
        self.assertEqual(z.gain[2], 0.)
        ix = np.r_[1, 2, 4, 5, 9]
        r = losses(self.y[ix], self.x[1, ix], np.arange(len(ix)), self.nu[ix])
        self.assertEqual(r["pairs"], 2)
        a = self.y-self.x[1]
        self.assertAlmostEqual(r["delta"], np.sum(np.diff(a, axis=0)[[1, 4]]**2))
