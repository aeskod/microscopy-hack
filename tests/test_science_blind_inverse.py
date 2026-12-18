import unittest

import numpy as np

from scripts.science_ipt_blind_inverse import cdf, curvature, shape_loss, stencil, synthetic


class BlindInverseTest(unittest.TestCase):
    def test_weight_transport_of_translated_shapes(self):
        e = np.arange(10.)
        left = 1 + np.maximum(0., 2-abs(e-2.))
        right = 4 + 3*np.maximum(0., 2-abs(e-6.))
        curves = cdf(np.stack([left, right]), e)
        self.assertAlmostEqual(shape_loss(curves[:1], curves[1:], e), 4.)
        np.testing.assert_allclose(curves[0], cdf(7 * left + 8, e))

    def test_curvature_uses_only_supported_local_neighbours(self):
        x = np.arange(18, 23)/10
        use = np.array([True, False, True, True, True])
        centers = stencil(x, use)
        np.testing.assert_array_equal(centers, [3])
        np.testing.assert_allclose(curvature(np.stack([x, 2*x], axis=1), centers), 0., atol=1.e-14)

    def test_synthetic_recall_matches_parameter_keys(self):
        e = np.arange(8.)
        curves = cdf(np.maximum(0., 2-abs(e-np.arange(2., 6.)[:, None])), e)[:, None, :]
        params = np.stack([e[:4], e[:4], e[:4]], axis=-1)
        self.assertEqual(synthetic(curves, curves, e, params)["exact"], 4)
        reversed_library = synthetic(curves, curves[::-1], e, params)
        self.assertEqual(reversed_library["exact"], 0)
        self.assertEqual(reversed_library["top5"], 4)


if __name__ == "__main__":
    unittest.main()
