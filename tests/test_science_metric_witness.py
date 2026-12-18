import unittest
import numpy as np

from cascade_science.metric_witness import design, direct, verify


class MetricWitnessTests(unittest.TestCase):
    def test_unknown_weights_can_reject(self):
        # Each rival loses in one channel. A mixture certifies that no metric rescues a.
        a = np.full((1, 2), 1.1)
        b = np.array([[[0., 1.4]], [[1.4, 0.]]])
        c = np.zeros_like(a)
        p = np.repeat(np.eye(1)[None], 2, 0)
        w, _, mix, gap, lower = verify(a, b, c, c, p)
        np.testing.assert_allclose(mix, .5)
        np.testing.assert_allclose(w, .5)
        np.testing.assert_allclose(lower, .23)
        self.assertAlmostEqual(gap, .23)

    def test_error_box_rescues(self):
        a = np.full((1, 2), 1.1)
        b = np.array([[[0., 1.4]], [[1.4, 0.]]])
        w, point, _, gap, _ = verify(a, b, 0.*a, .4*np.ones_like(a), np.ones((2, 1, 1)))
        np.testing.assert_allclose(point, .4)
        np.testing.assert_allclose(w, .5)
        self.assertLess(gap, 0.)

    def test_affine_loss_identity(self):
        rng = np.random.default_rng(906101)
        for _ in range(10):
            a, b = rng.normal(size=(5, 3)), rng.normal(size=(7, 5, 3))
            c, d = rng.normal(size=a.shape), rng.random(size=a.shape)
            p = rng.normal(size=(3, len(a), len(a)))
            k = design(a, b, c, d, p)
            w = rng.dirichlet(np.ones(3))
            u = 2*rng.random(size=a.shape)-1
            expected = direct(a, b, c+d*u, w, p)
            result = k.gap@w+np.einsum("vki,ik,k->v", k.response, u, w)
            np.testing.assert_allclose(result, expected, atol=1.e-12)

    def test_tie_and_boxes(self):
        c = np.ones((3, 1))
        _, _, _, gap, low = verify(c, c[None], c, c, np.eye(3)[None])
        np.testing.assert_equal(gap, 0.)
        np.testing.assert_array_equal(low, [0.])
        with self.assertRaises(ValueError):
            design(c, c[None], c, -c, np.eye(3)[None])


if __name__ == "__main__":
    unittest.main()
