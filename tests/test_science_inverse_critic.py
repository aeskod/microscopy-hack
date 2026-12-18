import unittest

import numpy as np

from science_ipt_inverse_critic import partitions, predictive, support


class InverseCriticTests(unittest.TestCase):
    def test_masks_retain_gaps_and_buffer(self):
        x = np.arange(12, 36)/10
        use = np.ones(len(x), bool)
        use[5] = False
        self.assertEqual(support(x, use)['steps'], 21)
        for center, train, test in partitions(x, use):
            self.assertTrue(np.all(abs(x[train]-int(center)) >= .399))
            self.assertTrue(np.all(abs(x[test]-int(center)) <= .201))

    def test_transfer_selection_independent_of_target(self):
        x = np.arange(12, 36)/10
        z = np.array([np.c_[x, x*x], np.c_[x, -x*x]])
        names = ['a', 'b']
        use = np.ones(len(x), bool)
        for other in z:
            result = predictive(x, z, dict(low=z[0], high=other), use, names, 'shape')
            self.assertEqual(result['chosen'], 'a')
            self.assertEqual(result['blocks']['2']['chosen'], 'a')
            self.assertAlmostEqual(result['blocks']['2']['losses']['ipt']['shape'], 0.)
        self.assertGreater(result['transfer']['high']['ipt']['shape'], 0.)


if __name__ == '__main__':
    unittest.main()
