"""Disagreement triggers a physical refit, not an automatic network override."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

from cascade_matcher.top3 import refine_disagreement


class TopThreeTests(unittest.TestCase):
    def setUp(self):
        self.search = Mock()
        self.sample = {"didv": object()}
        self.triple = [SimpleNamespace(name=name) for name in "ABC"]

    def test_unanimous_probe_needs_no_refit(self):
        result = refine_disagreement(self.search, self.sample, self.triple, ["A"] * 6)
        self.assertIsNone(result)
        self.search.refine_gate.assert_not_called()

    def test_one_dissent_is_enough_even_outside_shortlist(self):
        fits = tuple(SimpleNamespace(name=name, score=score)
                     for name, score in zip("ABC", (.91, .90, .97)))
        self.search.refine_gate.side_effect = fits
        result = refine_disagreement(self.search, self.sample, self.triple, list("AAAAAD"))
        self.assertEqual(self.search.refine_gate.call_args_list,
                         [call(self.sample, c) for c in self.triple])
        self.assertEqual(result, fits)
        self.assertEqual(max(result, key=lambda c: c.score).name, "C")

    def test_unanimous_challenger_still_requires_physical_evidence(self):
        self.search.refine_gate.side_effect = lambda _, c: SimpleNamespace(name=c.name, score=.99)
        fits = refine_disagreement(self.search, self.sample, self.triple, ["B"] * 6)
        self.assertEqual([c.name for c in fits], list("ABC"))
        self.assertEqual(max(fits, key=lambda c: c.score).name, "A")

    def test_exactly_three_distinct_names_and_six_votes(self):
        for candidates, votes in [
            (self.triple[:2], 6),
            (self.triple + [SimpleNamespace(name="D")], 6),
            (self.triple[:2] + [SimpleNamespace(name="A")], 6),
            (self.triple, 5),
            (self.triple, 7),
        ]:
            with self.subTest(candidates=candidates, votes=votes), self.assertRaises(ValueError):
                refine_disagreement(self.search, self.sample, candidates, ["A"] * votes)
        self.search.refine_gate.assert_not_called()
