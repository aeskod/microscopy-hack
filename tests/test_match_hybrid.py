"""Check the five-of-six rule without using scores or labels."""

import unittest

import numpy as np

from cascade_matcher.hybrid import choose


class HybridTests(unittest.TestCase):
    def test_support_for_runner_only(self):
        probe = np.arange(7)
        runner = probe + 10
        # Column k has exactly k votes for runner and 6-k for a third candidate.
        votes = np.where(np.arange(6)[:, None] < np.arange(7), runner, 42)
        expected = [0, 1, 2, 3, 4, 15, 16]
        np.testing.assert_array_equal(choose(probe, runner, votes), expected)
        np.testing.assert_array_equal(choose(probe, runner, votes[::-1]), expected)
        np.testing.assert_array_equal(probe, np.arange(7))

    def test_reject_misaligned_inputs(self):
        votes = np.ones((6, 2), dtype=int)
        for args in (([0, 1], [2], votes), ([[0, 1]], [2, 3], votes),
                     ([0, 1], [2, 3], votes.T), ([0, 1], [2, 3], votes[:5])):
            with self.subTest(args=args), self.assertRaises(ValueError):
                choose(*args)

    def test_reject_invalid_indices(self):
        for value in (-1, 0.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                choose([0], [1], np.full((6, 1), value))
