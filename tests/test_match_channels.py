"""Check file isolation, physical alignment, FFT weighting and paired scoring."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from cascade_hunters._pseudoexp import Grid, TheoryCascade

from cascade_matcher import Matcher
from cascade_matcher import benchmark
from cascade_matcher.channels import (
    SIGMA_BIAS_MV, SIGMA_GATE_V, aligned_maps, cosine_scores, evaluate_channels,
    fuse, lowpass, rank_channel,
)


class OnlySignal(dict):
    """Fail on access to any signal/metadata outside the allowed input."""

    def __getitem__(self, key):
        if key not in self:
            raise AssertionError(f"Attempt to read {key}")
        return super().__getitem__(key)


class ChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(851)
        cls.bias = Grid.like("wong2020-low").bias
        cls.gate = np.arange(-36., 39.)
        cls.didv = rng.lognormal(size=(len(cls.bias), len(cls.gate)))
        cls.current = np.cumsum(cls.didv * .0008, axis=0)
        w, nu = np.arange(-90., 91.), np.linspace(-4, 4, 81)
        cls.index = [
            dict(name="A", theta=1.02, eps=5., w0w1=.8),
            dict(name="B", theta=1.06, eps=6., w0w1=.7),
        ]
        library = {r["name"]: TheoryCascade(w, nu, rng.lognormal(size=(81, len(w))),
                                             rng.random((81, len(w)))) for r in cls.index}
        baseline = SimpleNamespace(index=cls.index, bias=cls.bias, cand={
            name: np.ones((150, 161)) for name in library
        })
        cls.matcher = Matcher(baseline)
        mock = patch("cascade_matcher.physical.load_theory", side_effect=library.__getitem__)
        mock.start()
        cls.addClassCleanup(mock.stop)

    def test_dev_loader_works_with_only_requested_file(self):
        with (TemporaryDirectory() as tmp, patch.object(benchmark, "data_dir", return_value=Path(tmp)),
              patch.object(benchmark.ch, "dev_answers", return_value={"x": {}}),
              patch.object(benchmark.ch, "pseudo_ids", return_value=["x"])):
            folder = Path(tmp) / "pseudo/dev/x"
            folder.mkdir(parents=True)
            for key in ("bias", "gate"):
                np.save(folder / f"{key}.npy", getattr(self, key))
            for channel in ("current", "didv"):
                path = folder / f"{channel}.npy"
                np.save(path, getattr(self, channel))
                case, = benchmark.dev_cases(channels=(channel,))
                self.assertEqual(set(case.sample), {"gate", "bias", channel})
                np.testing.assert_array_equal(case.sample[channel], getattr(self, channel))
                path.unlink()

    def test_isolation_and_aligned_control_for_both_grid_conventions(self):
        for channel, forbidden in (("current", "didv"), ("didv", "current")):
            with self.subTest(channel=channel):
                single = OnlySignal(bias=self.bias, gate=self.gate, **{channel: getattr(self, channel)})
                clean = rank_channel(self.matcher, single, channel)
                poisoned = rank_channel(self.matcher, dict(single, **{forbidden: np.nan}, truth="B"), channel)
                for variant in ("control", "fft"):
                    self.assertEqual(clean[variant][0], poisoned[variant][0])
                control = clean["control"][0]
                maps = aligned_maps(self.matcher._physical, single, control, channel == "current")
                np.testing.assert_allclose(cosine_scores(maps), [c.score for c in control], atol=2e-7)
                self.assertNotEqual(clean["fft"][0][0].score, control[0].score)
                with self.assertRaisesRegex(ValueError, "finite"):
                    rank_channel(self.matcher, single | {channel: np.full_like(self.didv, np.nan)}, channel)
                with self.assertRaisesRegex(ValueError, "shape"):
                    rank_channel(self.matcher, single | {channel: self.didv[:, :-1]}, channel)

    def test_physical_frequency_response_and_nontrivial_reranking(self):
        # Half-pixel cosine modes extend evenly at the two outer pixel faces.
        for ng, nb, dg, db in ((76, 151, 1., .8), (57, 150, .5, .4)):
            kg, kb = round(2 * ng * dg / 9.5), 9
            g = np.cos(np.pi * kg * (np.arange(ng) + .5) / ng)[:, None]
            b = np.cos(np.pi * kb * (np.arange(nb) + .5) / nb)
            gain = np.exp(-2 * np.pi**2 * ((SIGMA_GATE_V * kg / (2 * ng * dg))**2
                                            + (SIGMA_BIAS_MV * kb / (2 * nb * db))**2))
            np.testing.assert_allclose(lowpass(g * b, dg, db), gain * g * b, atol=1e-12)
            high = (-1.)**np.arange(ng)[:, None] * b
            maps = np.stack([g * b + high, high, g * b])
            self.assertEqual(cosine_scores(maps).argmax(), 0)
            self.assertEqual(cosine_scores(lowpass(maps, dg, db)).argmax(), 1)

    def test_fusion_matches_names_and_can_change_winner(self):
        a, b = [self.matcher._candidate(name, s, None) for name, s in (("A", .8), ("B", .7))]
        current = [self.matcher._candidate(name, s, None) for name, s in (("B", .9), ("A", .1))]
        top, other = fuse([a, b], current)
        self.assertEqual((top.name, other.name), ("B", "A"))
        self.assertAlmostEqual(top.score, .8)
        self.assertAlmostEqual(other.score, .45)

    def test_paired_run_matches_standalone_for_all_scores(self):
        sample = dict(gate=self.gate, bias=self.bias, didv=self.didv, current=self.current)
        answer = dict(self.index[0], cascade="A", level="hard", profile="mixed")
        cases = [benchmark.Case("sample", sample, answer)]
        result = evaluate_channels(self.matcher, cases)
        self.assertEqual(len(result["methods"]), 6)
        for channel in ("current", "didv"):
            single = OnlySignal({k: sample[k] for k in ("gate", "bias", channel)})
            separate = evaluate_channels(self.matcher, [benchmark.Case("sample", single, answer)], (channel,))
            for name, report in separate["methods"].items():
                self.assertEqual(report["cases"], result["methods"][name]["cases"])

    def test_stress_changes_only_current_with_identical_random_draws(self):
        rng = np.random.default_rng(708)
        theory = TheoryCascade(np.arange(-90., 91.), np.linspace(-4, 4, 81),
                               rng.lognormal(size=(81, 181)), rng.random((81, 181)))
        options = dict(seed=75, repeats=1)
        with patch.object(benchmark.ch, "load_theory", return_value=theory):
            regular = benchmark.synthetic_cases(self.matcher.baseline, **options)
            stress = benchmark.synthetic_cases(self.matcher.baseline, current_noise=.005, **options)
            for a, b in zip(regular, stress, strict=True):
                self.assertEqual((a.id, a.answer), (b.id, b.answer))
                self.assertEqual(a.nuisance | {"current_noise": .005}, b.nuisance)
                for key in ("bias", "gate", "didv"):
                    np.testing.assert_array_equal(a.sample[key], b.sample[key])
                self.assertFalse(np.array_equal(a.sample["current"], b.sample["current"]))


if __name__ == "__main__":
    unittest.main()
