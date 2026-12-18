"""Regression coverage for a 3–3 vote under distorted gate calibration."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import cascade_hunters as ch
from cascade_hunters._pseudo_set import LEVELS, PROFILES, params_for
from cascade_hunters._pseudoexp import Grid, make_pseudo
from cascade_matcher import Matcher
from cascade_matcher.physical import PhysicalSearch


class TieTests(unittest.TestCase):
    def test_only_split_across_first_two(self):
        search = Mock()
        pair = [SimpleNamespace(name="A"), SimpleNamespace(name="B")]
        for votes in ("AAABBC", "ABBBBB", "AAAACC", "CCCCCC"):
            self.assertIsNone(PhysicalSearch.refine_tie(search, {}, pair, votes))
        search.refine_gate.assert_not_called()
        search.refine_gate.side_effect = lambda sample, c: c
        refined = PhysicalSearch.refine_tie(search, {}, pair, "ABBABA")
        self.assertEqual(refined, tuple(pair))

    @unittest.skipUnless(os.environ.get("CASCADE_HUNTERS_DATA") and
                         (Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))/"theory"/"ipt").is_dir(),
                         "requires the local IPT snapshot")
    def test_contest_274(self):
        truth = "th1.06_w0.7_xi10_eps6"
        neighbor = "th1.08_w0.7_xi10_eps6"
        rng = np.random.default_rng(1101479551)
        params = params_for(PROFILES["miscalibrated"], LEVELS["hard"], rng, jitter=(.7, 1.3))
        pe = make_pseudo(ch.load_theory(truth), params, Grid.like(), rng, max_nu_gap=.151)
        sample = {k: pe[k].astype(np.float32).astype(float) for k in ("bias", "gate", "didv")}
        matcher = Matcher()
        pair = matcher.rank(sample, method="probe", limit=2)
        self.assertEqual([c.name for c in pair], [neighbor, truth])
        first, second = matcher._physical.refine_tie(sample, pair, [neighbor, truth]*3)
        self.assertGreater(second.score, first.score)
        self.assertGreater(second.score, .99)
        for old, new in zip(pair, (first, second)):
            self.assertGreaterEqual(new.score, old.score)
            self.assertEqual(old.calibration.bias_offset, new.calibration.bias_offset)
            self.assertEqual(old.calibration.tip_slope, new.calibration.tip_slope)
