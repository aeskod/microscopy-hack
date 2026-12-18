import unittest

import numpy as np

from cascade_science.thf_reference import Lattice, Model, hamiltonian, mesh
from cascade_science.tunneling import (PH, common_shape, cone_fit, fixed, local, matrix,
                                       positive, reflect, shape)


class TunnelingTests(unittest.TestCase):
    def test_symmetries_and_reduction(self):
        p = Model()
        for n in (3, 6, 9):
            k, weights = mesh(p, n)
            h = hamiltonian(p, k)
            np.testing.assert_allclose(PH[:, None]*h*PH, -hamiltonian(p, -k))
            full = Lattice(h, weights, False)
            reduced = Lattice(h, weights)
            f = np.array([3+2j, -19+4j, 8+1j, 55+.07j])
            c = np.array([-4+3j, 1+5j, 9+1j, 42+1j])
            x = local(full, f, c)
            y = local(reduced, f, c, check=False)
            np.testing.assert_allclose(x, y, atol=1.e-12, rtol=1.e-11)
            np.testing.assert_allclose(local(full, -f.conj(), -c.conj()), -reflect(x.conj()), atol=2.e-13)
            a, b = reduced.green(f, c)
            np.testing.assert_allclose(x @ fixed(), 4*a+.8*b, atol=1.e-12)
            self.assertGreaterEqual(np.linalg.eigvalsh(-matrix(x).imag).min(), 0.)

    def test_projection_and_dual(self):
        rng = np.random.default_rng(6823)
        for _ in range(30):
            t = rng.normal(size=5)
            a = positive(t)
            b = positive(-t)
            self.assertGreater(np.linalg.eigvalsh(matrix(a)).min(), -5.e-14)
            self.assertAlmostEqual(a @ b, 0., places=12)
            np.testing.assert_allclose(t, a-b, atol=1.e-13)

    def test_known_coherent_signal(self):
        rng = np.random.default_rng(4234)
        x = rng.normal(size=(30, 7, 5))
        w = [1., 2., -1.3, .2, 0.]
        y = x @ w+rng.normal(size=7)
        fit = cone_fit(x, y, profile=True)
        np.testing.assert_allclose(fit.weights, w, atol=1.e-8)
        np.testing.assert_allclose(fit.predict(x), y, atol=1.e-8)
        self.assertGreater(cone_fit(x, y, "incoherent", True).ratio, .05)

    def test_constrained_lower_bound_and_controls(self):
        rng = np.random.default_rng(35656)
        for x in [rng.normal(size=(22, 5)), rng.normal(size=(21, 9, 5))]:
            y = rng.normal(size=x.shape[:-1])
            ratios = [cone_fit(x, y, method).ratio for method in ("free", "coherent", "incoherent", "fixed")]
            self.assertGreaterEqual(min(np.diff(ratios)), -1.e-8)
            self.assertLessEqual(ratios[-1], 1.+1.e-10)
            result = cone_fit(x, y)
            self.assertLessEqual(result.relative_gap, 1.e-8)
            np.testing.assert_allclose(result.weights, positive(result.weights), atol=1.e-12)

    def test_shape_minimization(self):
        x = np.array([1., 0., -2.])
        z = np.array([1., 2., -3.])
        self.assertAlmostEqual(common_shape(x, 2*x+1), 0.)
        self.assertAlmostEqual(common_shape(x, -x), 2.)
        best = shape(shape(x)+shape(z))
        err = np.linalg.norm(shape(x)-best)**2+np.linalg.norm(shape(z)-best)**2
        self.assertAlmostEqual(err/2, common_shape(x, z))
        with self.assertRaises(ValueError):
            shape(np.zeros((1, 5)))


if __name__ == "__main__":
    unittest.main()
