import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import cascade_hunters as ch

from scripts import cpu_distort_scale as scale


class ScaleTests(unittest.TestCase):
    def test_no_overlap(self):
        coverage = np.zeros((86, 501), dtype=int)
        for stage, lo, hi in scale.STAGES:
            for i, start, stop in scale.jobs(lo, hi):
                coverage[i, start:stop] += 1
            if stage != "holdout":
                np.testing.assert_array_equal(coverage[:, :hi], 1)
                np.testing.assert_array_equal(coverage[:, hi:500], 0)
        np.testing.assert_array_equal(coverage, 1)

    def test_resume_and_detect_corruption(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            (root / "blocks").mkdir()
            job = (85, 499, 500)
            args = root, job, ch.theory_index()[85], None, None
            record, reused, _ = scale.task(*args)
            self.assertFalse(reused)
            keys = np.load(root / record["keys"], allow_pickle=False)
            self.assertEqual(keys[-1].tolist(), [85, 499, 2, 3])
            with patch.object(scale, "spectra", side_effect=AssertionError("unneeded generation")):
                check, reused, _ = scale.task(*args)
                self.assertTrue(reused)
                self.assertEqual(check, record)
                path = root / record["fft"]
                path.chmod(0o600)
                with path.open("r+b") as f:
                    f.seek(-4, 2)
                    last = f.read(1)[0]
                    f.seek(-4, 2)
                    f.write(bytes([last ^ 1]))
                with self.assertRaisesRegex(ValueError, "Corrupt block"):
                    scale.task(*args)

    def test_manifest_cannot_change(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "A.json"
            scale.publish(path, {"count": 5160})
            scale.publish(path, {"count": 5160})
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                scale.publish(path, {"count": 1032})
            self.assertEqual(json.loads(path.read_text()), {"count": 5160})
            self.assertEqual(path.stat().st_mode & 0o222, 0)

    def test_failure_is_visible(self):
        with TemporaryDirectory() as work, patch.dict("os.environ", OMP_NUM_THREADS="2"):
            root = Path(work)
            with self.assertRaises(RuntimeError):
                scale.generate(root, None, 1)
            status = json.loads((root / "status.json").read_text())
            self.assertEqual(status["state"], "error")
            self.assertIn("thread limits", status["error"])
            self.assertFalse((root / "A.json").exists())
