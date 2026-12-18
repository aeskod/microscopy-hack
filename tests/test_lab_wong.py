import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts import lab_wong

DATA = Path(os.environ.get("CASCADE_HUNTERS_DATA", lab_wong.ROOT / "data/cascade-hunters-1f0c22f"))
PLOTS = lab_wong.ROOT / "outputs/jury-science-20261218/report/plots.npz"


class WongInputsTest(unittest.TestCase):
    def test_rejects_relative_snapshot(self):
        with patch.dict(os.environ, CASCADE_HUNTERS_DATA="data"), self.assertRaises(ValueError):
            lab_wong.load_wong()

    def test_missing_results(self):
        with patch.object(lab_wong, "RESULTS", lab_wong.ROOT / "missing-results"):
            with self.assertRaises(FileNotFoundError):
                lab_wong.load_wong()

    def test_rejects_reversed_grid(self):
        with patch.object(np, "load") as load:
            load.return_value.__enter__.return_value = {"nu": lab_wong.NU[::-1]}
            with self.assertRaisesRegex(ValueError, "grid"):
                lab_wong.load_wong()


@unittest.skipUnless(
    (DATA / "theory/ipt/index.csv").is_file()
    and (lab_wong.RESULTS / "wong_fits.npz").is_file()
    and (lab_wong.RESULTS / "wong_ranks.csv").is_file(),
    "Requires the local Cascade Hunters snapshot and saved Wong results",
)
class WongReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(lab_wong, "render", wraps=lab_wong.render) as render:
            cls.result = lab_wong.load_wong()
            render.assert_called_once()
            call = render.call_args
            cls.rendered = call.args[0].points[call.kwargs["model"]].name

    def test_two_candidates_and_errors(self):
        result = self.result
        json.dumps(result, allow_nan=False)
        observed = np.asarray(result["observed"])
        self.assertEqual(observed.shape, (len(result["bias"]), len(result["nu"])))
        first, second = result["candidates"]
        self.assertEqual(self.rendered, second["name"])
        for row, rank, theta, rmse in ((first, 1, 1.08, 5.01567154), (second, 2, 1.06, 5.01954119)):
            self.assertEqual((row["rank"], row["theta"], row["eps"], row["w0w1"]),
                             (rank, theta, 10, 0.7))
            model = np.asarray(row["model"])
            self.assertEqual(model.shape, observed.shape)
            self.assertAlmostEqual(row["rmse"], rmse, places=6)
            self.assertAlmostEqual(row["rmse"], np.sqrt(np.mean((observed - model) ** 2)))

    def test_rejects_prediction_inconsistent_with_ranking(self):
        flat = np.zeros((1, lab_wong.NU.size, lab_wong.BIAS.size))
        with patch.object(lab_wong, "render", return_value=flat):
            with self.assertRaisesRegex(ValueError, "ranking disagree"):
                lab_wong.load_wong()

    @unittest.skipUnless(PLOTS.is_file(), "Requires the local jury figure archive")
    def test_exact_figure_data(self):
        result = self.result
        with np.load(PLOTS, allow_pickle=False) as plots:
            for key in ("bias", "nu"):
                np.testing.assert_array_equal(result[key], plots[key])
            np.testing.assert_array_equal(result["observed"], plots["low_both_experiment"].T)
            np.testing.assert_array_equal(result["candidates"][0]["model"],
                                          plots["low_both_prediction"].T)
            np.testing.assert_array_equal(result["high_cuts"], plots["fine_cuts"])
