import unittest

import numpy as np

from cascade_science.experiment import BIAS
from cascade_science.peak_tracks import Settings, analyze, pair_indices
from cascade_science.peak_tracks_controls import Example, example, score, summarize


def line(v):
    return np.exp(-0.5 * ((BIAS - v) / 1.6)**2)


class PeakTrackTests(unittest.TestCase):
    def test_strict_threshold_and_unmodified_positions(self):
        for distance in (7, 8, 9, 19):
            y = [line(0), line(0), line(distance), line(distance)]
            for settings in (None, Settings(), Settings(multiscale=True)):
                rows, _, _ = analyze(y, settings)
                self.assertEqual(rows[1].label, "jump" if distance > 8 else "quiet")
                self.assertEqual(rows[1].after - rows[1].before, distance)

    def test_exchange_retains_both_links(self):
        a, b = line(1), line(15)
        y = [a + 2 * b, 2 * line(0) + b]
        self.assertEqual(analyze(y)[0][0].label, "jump")
        for settings in (Settings(), Settings(multiscale=True)):
            rows, _, links = analyze(y, settings)
            self.assertEqual(rows[0].label, "exchange")
            self.assertEqual(links[0], {37: 36, 51: 51})

    def test_partial_and_break_are_not_forced_links(self):
        a, b = line(-10), line(10)
        for y in ([a + 2 * b, a], [a, a + 2 * b]):
            rows, _, links = analyze(y, Settings())
            self.assertEqual(rows[0].label, "partial")
            self.assertEqual(links[0], {26: 26})
            self.assertTrue(rows[0].uncertain)
        rows, _, links = analyze([a, b], Settings())
        self.assertEqual(rows[0].label, "break")
        self.assertEqual(links[0], {})

    def test_edge_and_missing_columns(self):
        for edge in (-36, 35, 36):
            rows, _, _ = analyze([line(edge), line(0)], Settings())
            self.assertEqual(rows[0].label, "edge")
        with self.assertRaises(ValueError):
            analyze([line(5), np.full_like(BIAS, np.nan), line(-8)], Settings())

    def test_matching_prefers_cardinality_then_distance(self):
        self.assertEqual(pair_indices([1, 2], [0, 1]), [(1, 0), (2, 1)])
        self.assertEqual(pair_indices([1, 2], [2]), [(2, 2)])
        self.assertEqual(pair_indices([1], [3]), [])
        self.assertEqual(pair_indices([], [1]), [])

    def test_one_hit_and_one_extra_in_tolerance(self):
        y = np.array([line(0), line(0), line(12), line(0)])
        result = score(Example(y, 1, 0, 12, True), analyze(y)[0])
        self.assertEqual((result["tp"], result["fp"], result["exact"]), (1, 1, 1))
        self.assertEqual(result["error_mv"], 0)
        later = score(Example(y, 0, 0, 12, True), analyze(y)[0])
        self.assertEqual(later["error_columns"], 1)
        self.assertEqual(summarize([result, later])["mae_columns"], 0.5)

    def test_twins_change_truth_only(self):
        jump = example(98, "jump", 0.35, 0)
        other = example(98, "replacement", 0.35, 0)
        np.testing.assert_array_equal(jump.values, other.values)
        self.assertTrue(jump.positive)
        self.assertFalse(other.positive)
        self.assertFalse(np.array_equal(jump.values, example(99, "jump", 0.35, 0).values))

    def test_unknowns_remain_in_denominator(self):
        y = np.array([line(0), line(36)])
        rows = analyze(y, Settings())[0]
        sample = Example(y, 0, 0, 36, True)
        strict = summarize([score(sample, rows)])
        self.assertEqual(strict["sensitivity"], 0)
        self.assertEqual(strict["unknown_candidates"], 1)
        self.assertEqual(score(sample, rows, include_unknown=True)["tp"], 1)


if __name__ == "__main__":
    unittest.main()
