"""Exercise the official submission format and atomic local output."""

from contextlib import redirect_stderr
import csv
from dataclasses import dataclass
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import match_submit as submit


@dataclass
class Calibration:
    gate_offset: float = 0.25
    gate_scale: float = 0.96


class TestSubmission(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.output = self.root / "submission.csv"
        self.diagnostics = self.root / "rankings.jsonl"
        self.ids = [f"pe_{i:04d}" for i in range(240)]
        self.best = SimpleNamespace(name="best", score=0.875, theta=1.035, eps=5.5,
                                    w0w1=0.8, calibration=Calibration())
        self.second = SimpleNamespace(name="second", score=0.75, theta=1.05, eps=6,
                                      w0w1=0.8, calibration=Calibration())
        self.outside = SimpleNamespace(name="outside", score=0.5, theta=1.05, eps=6,
                                       w0w1=0.7, calibration=Calibration())
        self.measurements = {"bias": np.array([-1.0, 1.0]), "gate": np.array([0.0]),
                             "didv": np.ones((2, 1)), "current": np.zeros((2, 1))}
        self.matcher = Mock()
        self.matcher.rank.return_value = [self.best, self.second, self.outside]
        self.load = self.enterContext(patch.object(submit.ch, "load_pseudo", side_effect=self.sample))

    def sample(self, pid, split):
        self.assertEqual(split, "test")
        return {**self.measurements, "meta": {"id": pid, "level": "hard"}}

    def test_official_id_count_uniqueness_and_shape(self):
        with patch.object(submit.ch, "pseudo_ids", return_value=self.ids) as listing:
            self.assertEqual(submit.official_test_ids(), self.ids)
            listing.assert_called_once_with("test")
        for ids in (self.ids[:-1], [*self.ids[:-1], self.ids[0]], [*self.ids[:-1], "broken"]):
            with self.subTest(last_id=ids[-1], length=len(ids)):
                with patch.object(submit.ch, "pseudo_ids", return_value=ids):
                    with self.assertRaises(ValueError):
                        submit.official_test_ids()

    def test_export_has_every_id_and_diagnostics_preserve_fit(self):
        count = submit._write_submission(self.output, self.ids, self.matcher, method="affine",
                                         diagnostics=self.diagnostics, top_k=1)
        self.assertEqual(count, 240)
        with self.output.open(newline="") as source:
            rows = list(csv.reader(source))
        self.assertEqual(rows[0], ["id", "theta", "eps", "w0w1"])
        self.assertEqual(rows[1:], [[pid, "1.035", "5.5", "0.8"] for pid in self.ids])
        records = [json.loads(line) for line in self.diagnostics.read_text().splitlines()]
        self.assertEqual([record["id"] for record in records], self.ids)
        self.assertEqual(records[0], {
            "id": self.ids[0], "level": "hard", "method": "affine", "score_gap": 0.125,
            "near_score_gap": 0.375,
            "candidates": [{"name": "best", "score": 0.875, "theta": 1.035, "eps": 5.5,
                            "w0w1": 0.8, "calibration": {"gate_offset": 0.25, "gate_scale": 0.96}}],
        })
        self.assertEqual(self.load.call_count, 240)
        self.assertEqual(self.matcher.rank.call_count, 240)
        self.matcher.rank.assert_any_call(self.measurements, method="affine", limit=None)

    def test_near_gap_matches_the_inclusive_theta_and_eps_and_strict_ratio_cutoffs(self):
        winner = SimpleNamespace(theta=0.0, eps=0.0, w0w1=0.0, score=1.0)
        within = SimpleNamespace(theta=0.021, eps=1.0001, w0w1=5e-7, score=0.875)
        self.assertIsNone(submit._near_score_gap([winner, within]))
        for field, value in (("theta", 0.021001), ("eps", 1.000101), ("w0w1", 1e-6)):
            with self.subTest(field=field):
                outside = SimpleNamespace(**(vars(within) | {field: value, "score": 0.75}))
                self.assertEqual(submit._near_score_gap([winner, within, outside]), 0.25)

    def test_progress_stderr_reports_intervals_and_final_partial_interval(self):
        messages = StringIO()
        with redirect_stderr(messages):
            submit._write_submission(self.output, self.ids[:5], self.matcher, method="affine",
                                     progress_every=2)
        self.assertEqual(messages.getvalue().splitlines(), [
            "Matched 2/5 test maps", "Matched 4/5 test maps", "Matched 5/5 test maps",
        ])
        self.matcher.rank.assert_called_with(self.measurements, method="affine", limit=1)

    def test_validator_rejects_incomplete_invalid_and_duplicate_rows(self):
        header = "id,theta,eps,w0w1\n"
        rows = [f"{pid},1.035,5.5,0.8\n" for pid in self.ids]
        cases = {
            "header": "id,eps,theta,w0w1\n" + "".join(rows),
            "missing": header + "".join(rows[:-1]),
            "duplicate": header + "".join(rows[:-1] + rows[:1]),
            "unexpected": header + "".join(rows[:-1] + ["pe_9999,1.035,5.5,0.8\n"]),
            "non-finite": header + "".join(rows[:-1] + [f"{self.ids[-1]},nan,5.5,0.8\n"]),
            "nonnumeric": header + "".join(rows[:-1] + [f"{self.ids[-1]},1.035,,0.8\n"]),
            "four fields": header + "".join(rows[:-1] + [f"{self.ids[-1]},1.035,5.5,0.8,extra\n"]),
        }
        for error, content in cases.items():
            with self.subTest(error=error):
                self.output.write_text(content)
                with self.assertRaisesRegex(ValueError, error):
                    submit.validate_submission(self.output, self.ids)

    def test_inference_failure_preserves_existing_outputs_and_removes_staging(self):
        self.output.write_text("previous CSV")
        self.diagnostics.write_text("previous diagnostics")
        self.matcher.rank.side_effect = [[self.best, self.second], ValueError("invalid sample")]
        with self.assertRaisesRegex(ValueError, "invalid sample"):
            submit._write_submission(self.output, self.ids, self.matcher, method="affine",
                                     diagnostics=self.diagnostics)
        self.assertEqual(self.output.read_text(), "previous CSV")
        self.assertEqual(self.diagnostics.read_text(), "previous diagnostics")
        self.assertEqual(set(self.root.iterdir()), {self.output, self.diagnostics})

    def test_validation_failure_preserves_existing_csv(self):
        self.output.write_text("previous CSV")
        self.best.theta = float("inf")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            submit._write_submission(self.output, self.ids, self.matcher, method="affine")
        self.assertEqual(self.output.read_text(), "previous CSV")
        self.assertEqual(set(self.root.iterdir()), {self.output})

    def test_output_cannot_write_into_dataset_through_symlink(self):
        dataset = self.root / "data"
        dataset.mkdir()
        alias = self.root / "alias"
        alias.symlink_to(dataset, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "read-only dataset"):
            submit._destination(alias / "submission.csv", dataset)
