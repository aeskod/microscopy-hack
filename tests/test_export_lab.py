import base64
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from scripts.export_lab import build_html, encode_columns, write_data


class ExportLabTest(unittest.TestCase):
    def test_preserve_binary64(self):
        bank = {}
        models = {"baseline": [[1., 1.], [2., 2.]], "probe": [[1. + 2**-52], [2.]]}
        self.assertEqual(encode_columns(models, bank), {"baseline": [0, 0], "probe": [1]})
        self.assertEqual(len(bank), 2)
        with self.assertRaises(ValueError):
            encode_columns({"probe": [[np.nan]]}, bank)

    def test_both_builds_share_data(self):
        lab = Mock()
        lab.templates.return_value = ["t1", "t2"]
        lab.samples.return_value = ["s1", "s2"]
        lab.compare.return_value = {"candidates": [{"name": "t1"}, {"name": "t2"}]}
        lab.models.side_effect = lambda s, t: {
            "baseline": [[1, 2], [3, 4]], "probe": [[int(s[-1]), 2], [int(t[-1]), 4]]
        }
        with TemporaryDirectory() as folder:
            site = Path(folder) / "site"
            site.mkdir()
            offline = Path(folder) / "lab.html"
            write_data(site, lab, {"nu": [-1.8]})
            build_html(site, offline)
            page = offline.read_text()
            for path in site.glob("*.bin"):
                self.assertIn(base64.b64encode(path.read_bytes()).decode(), page)
            for sample in lab.samples():
                data = json.loads(gzip.decompress((site / f"{sample}.bin").read_bytes()))
                for name in lab.templates():
                    raw = gzip.decompress((site / f"{name}.bin").read_bytes())
                    bank = np.frombuffer(raw, dtype="<f8").reshape(-1, 2)
                    for method, grid in lab.models(sample, name).items():
                        np.testing.assert_array_equal(bank[data["refs"][name][method]].T, grid)
            for html in (page, (site / "index.html").read_text()):
                self.assertNotIn('src="/lab.js"', html)
                self.assertNotIn('href="/lab.css"', html)
                self.assertNotIn('from "./', html)
                self.assertIn("new ResizeObserver", html)
