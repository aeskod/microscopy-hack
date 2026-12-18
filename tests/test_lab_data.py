import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from cascade_hunters.score import score

from scripts.lab_data import LabData

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
PLOTS = ROOT / "outputs/jury-science-20261218/report/plots.npz"
BENCHMARK = ROOT / "outputs/matching/hf-1f0c22f/dev.json"


class LabOfflineTest(unittest.TestCase):
    def test_no_hub_fallback(self):
        with patch.dict(os.environ, CASCADE_HUNTERS_DATA=""), self.assertRaises(RuntimeError):
            LabData()


@unittest.skipUnless(
    (DATA / "pseudo/dev/pe_2659/didv.npy").is_file(),
    "Requires the local 1f0c22f snapshot",
)
class LabDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = LabData()
        cls.result = cls.lab.compare("pe_2659")

    def test_only_dev_ids_and_known_templates(self):
        self.assertEqual(len(set(self.lab.samples())), 60)
        with self.assertRaises(ValueError):
            self.lab.compare("../test")
        with self.assertRaises(ValueError):
            self.lab.models("pe_2659", "../unknown")

    def test_no_answer_or_metadata_during_ranking(self):
        sample = self.lab.samples()[0]
        matcher = self.lab._matcher
        with (patch.object(matcher, "rank", wraps=matcher.rank) as rank,
              patch("scripts.lab_data.ch.dev_answers", return_value={sample: {"cascade": "decoy"}}) as answers):
            result = self.lab.compare(sample)
        self.assertEqual(result["source"], "decoy")
        self.assertNotEqual(result["candidates"][0]["name"], "decoy")
        self.assertEqual([c.kwargs["method"] for c in rank.call_args_list], ["baseline", "probe"])
        for call in rank.call_args_list:
            self.assertEqual(set(call.args[0]), {"gate", "bias", "didv"})
        answers.assert_called_once_with()

    def test_report_example_and_independent_winners(self):
        result = self.result
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["source"], "th1.02_xi10_eps8")
        winner = result["candidates"][0]
        self.assertEqual(winner["name"], result["source"])
        self.assertEqual((winner["baseline"]["rank"], winner["probe"]["rank"]), (18, 1))
        self.assertAlmostEqual(winner["baseline"]["score"], .67096597, places=6)
        self.assertAlmostEqual(winner["probe"]["score"], .98370028, places=6)
        baseline = min(result["candidates"], key=lambda c: c["baseline"]["rank"])
        self.assertEqual(baseline["name"], "th1.06_xi10_eps8")
        self.assertAlmostEqual(baseline["baseline"]["score"], .75806244, places=6)
        j = result["gate"].index(19)
        maps = [result["observed"], result["models"]["baseline"], result["models"]["probe"],
                self.lab.models("pe_2659", baseline["name"])["baseline"]]
        peaks = [result["bias"][np.argmax(np.array(m)[:, j])] for m in maps]
        np.testing.assert_allclose(peaks, [-23, -7.8, -23, -9.4])

    def test_displayed_maps_reproduce_both_rankings(self):
        result = self.result
        observed = np.array(result["observed"])
        self.assertEqual(observed.shape, (len(result["bias"]), len(result["gate"])))
        self.assertLessEqual(max(map(abs, result["bias"])), 60)
        np.testing.assert_allclose(observed.mean(axis=0), 1, atol=1e-7)
        rows = result["candidates"]
        self.assertEqual(len({row["name"] for row in rows}), 86)
        for method in ("baseline", "probe"):
            ordered = sorted((r[method] for r in rows), key=lambda r: r["rank"])
            self.assertEqual([r["rank"] for r in ordered], list(range(1, 87)))
            self.assertTrue(np.all(np.diff([r["score"] for r in ordered]) <= 0))
        for row in rows:
            for method, model in self.lab.models("pe_2659", row["name"]).items():
                axis = 0 if method == "probe" else None
                x = observed - observed.mean(axis=axis)
                y = np.array(model) - np.mean(model, axis=axis)
                self.assertEqual(x.shape, y.shape)
                similarity = np.sum(x*y)/(np.linalg.norm(x)*np.linalg.norm(y))
                self.assertAlmostEqual(similarity, row[method]["score"], delta=1e-6)

    @unittest.skipUnless(PLOTS.is_file(), "Requires the local jury figure archive")
    def test_agreement_with_archived_figure(self):
        result = self.result
        j = result["gate"].index(19)
        with np.load(PLOTS, allow_pickle=False) as plots:
            np.testing.assert_array_equal(result["gate"], plots["gate"])
            np.testing.assert_allclose(result["bias"], plots["voltage"], atol=1e-5)
            # The report reconstructs from float32 file axes. The matcher uses its
            # native double-precision grid, including the Gaussian smoothing pitch.
            for actual, name in [(result["observed"], "input_norm"),
                                 (result["models"]["probe"], "aligned"),
                                 (np.array(result["models"]["baseline"])[:, j], "nominal_19")]:
                np.testing.assert_allclose(actual, plots[name], atol=.002, rtol=0)

    @unittest.skipUnless(BENCHMARK.is_file(), "Requires the saved dev benchmark")
    def test_methods_table_against_organisers_scorer(self):
        import cascade_hunters as ch

        answers = ch.dev_answers()
        methods = json.loads(BENCHMARK.read_text())["methods"]
        for method, exact, near, weighted in (("baseline", 43, 51, 83.33), ("probe", 60, 60, 100)):
            predictions = {row["id"]: row["prediction"] for row in methods[method]["cases"]}
            self.assertEqual(set(predictions), set(answers))
            result = score(predictions, answers)
            self.assertEqual(sum(v["n"] * v["exact"] for k, v in result.items() if k != "overall"), exact)
            self.assertEqual(sum(v["n"] * v["near"] for k, v in result.items() if k != "overall"), near)
            self.assertAlmostEqual(result["overall"] * 100, weighted, places=2)
