"""Regression checks for the competition replay and its independent digests."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import match_frozen


class FrozenTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def report(self, refined):
        (self.folder / "report.json").write_text(json.dumps({"refined": refined}))

    def votes(self, split):
        votes = np.zeros((6, 60 if split == "dev" else 240), dtype=np.int16)
        np.savez(self.folder / "predictions.npz", votes=votes)
        digest = hashlib.sha256(votes.tobytes()).hexdigest()
        return patch.dict(match_frozen.VOTES_SHA256, {split: digest})

    def test_reject_changed_vote_or_inexact_dev(self):
        levels = {k: dict(n=20, missing=0, exact=1., near=1.) for k in ("easy", "medium", "hard")}
        self.report(levels)
        with self.assertRaisesRegex(ValueError, "votes"):
            with self.votes("test"):
                match_frozen.verify("dev", self.folder)
        with self.votes("dev"):
            match_frozen.verify("dev", self.folder)
            levels["easy"]["exact"] = .95
            self.report(levels)
            with self.assertRaisesRegex(ValueError, "easy"):
                match_frozen.verify("dev", self.folder)

    def test_csv_must_match_even_when_format_is_valid(self):
        self.report({"validated": 240})
        path = self.folder / "refined.csv"
        path.write_bytes(b"expected")
        with self.votes("test"), patch.object(match_frozen, "CSV_SHA256", hashlib.sha256(b"expected").hexdigest()):
            match_frozen.verify("test", self.folder)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "submission"):
                match_frozen.verify("test", self.folder)
