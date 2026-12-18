import unittest

import numpy as np

from cascade_science.refinement import budget_threshold, train


class RefinementRuleTests(unittest.TestCase):
    def test_tied_threshold(self):
        self.assertEqual(budget_threshold([1, 2, 3, 3, 4], .4), 3)
        self.assertEqual(budget_threshold([1, 2, 3], 0.), 3)
        with self.assertRaises(ValueError):
            budget_threshold([np.nan, 0.], .5)

    def test_small_leaves(self):
        x = np.arange(100)[:, None]
        m = train(x, x[:, 0] >= 90)
        self.assertEqual(m.upper.size, 30)
        self.assertEqual(m.lower.hits, 0)
        np.testing.assert_allclose(m.risk(np.array([[0], [99], [90]])), [0., 1/3, 1/3])

    def test_adjacent_floats(self):
        a = np.nextafter(1., 2.)
        b = np.nextafter(a, 2.)
        x = np.repeat([a, b], 31)[:, None]
        y = x[:, 0] == b
        np.testing.assert_array_equal(train(x, y).risk(x), y)

    def test_multidimensional(self):
        x = np.column_stack([np.tile([1., 2., 3.], 40), np.ones(120)])
        label = x[:, 0] == 2
        rule = train(x, label)
        np.testing.assert_array_equal(rule.risk(x), label)
        np.testing.assert_allclose(train(x, label, depth=0).risk(x), 1/3)
        with self.assertRaises(ValueError):
            train(x[:1], label)


if __name__ == "__main__":
    unittest.main()
