import base64
import gzip
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from scripts.export_lab import build_html, compact_text, encode_columns, pack_12bit, pack_bank, write_data


class ExportLabTest(unittest.TestCase):
    def test_preserve_binary64(self):
        bank = {}
        models = {"baseline": [[1., 1.], [2., 2.]], "probe": [[1. + 2**-52], [2.]]}
        self.assertEqual(encode_columns(models, bank), {"baseline": [0, 0], "probe": [1]})
        self.assertEqual(len(bank), 2)
        with self.assertRaises(ValueError):
            encode_columns({"probe": [[np.nan]]}, bank)

    @staticmethod
    def decode(payload, height):
        js = """
        import {readFileSync} from 'node:fs';
        const source = readFileSync('lab/static.js').toString('base64');
        const {decodeBank} = await import('data:text/javascript;base64,' + source);
        const input = Uint8Array.from(readFileSync(0));
        const decoded = decodeBank(input.buffer, Number(process.argv[1]));
        process.stdout.write(Buffer.from(decoded.buffer));
        """
        return subprocess.check_output(
            ["node", "--input-type=module", "-e", js, str(height)],
            input=payload, cwd=Path(__file__).resolve().parents[1],
        )

    @unittest.skipUnless(shutil.which("node"), "Node required for JS decoding")
    def test_12bit_peaks_and_odd_payload(self):
        values = np.array([[0., 0.999999, 1.], [2., 2., 2.], [3., 0.12345, 3.]], dtype="<f8")
        bank = dict.fromkeys(row.tobytes() for row in values)
        decoded = np.frombuffer(self.decode(pack_12bit(bank), 3), dtype="=f8").reshape(3, 3)
        np.testing.assert_array_equal(decoded.argmax(axis=1), values.argmax(axis=1))
        np.testing.assert_array_equal(decoded.max(axis=1), values.max(axis=1))
        np.testing.assert_allclose(decoded, values, atol=0.001)

    @unittest.skipUnless(shutil.which("node"), "Node required for JS decoding")
    def test_browser_decoder_is_bit_exact(self):
        values = np.array([[1., 1.25, 0., 0.125], [1. + 2**-52, -0., np.pi, 4.],
                           [2., 0., 1., 3.]], dtype="<f8")
        bank = dict.fromkeys(row.tobytes() for row in values)
        decoded = self.decode(pack_bank(bank), 4)
        self.assertEqual(decoded, values.astype("=f8").tobytes())

    @unittest.skipUnless(shutil.which("node"), "Node required for JS decoding")
    def test_compact_payloads(self):
        # Cover every padding length and every possible input byte.
        data = [bytes(range(256)) + bytes(i) for i in range(15)]
        encoded = [compact_text(item) for item in data]
        for text in encoded:
            self.assertNotIn(b"<", text)
            self.assertNotIn(b"\r", text)
        js = """
        import {readFileSync} from 'node:fs';
        const source = readFileSync('lab/static.js').toString('base64');
        const {decodeCompact} = await import('data:text/javascript;base64,' + source);
        for (const [text, length] of JSON.parse(readFileSync(0, 'utf8')))
            process.stdout.write(decodeCompact(text, length));
        """
        payloads = [(text.decode("cp1252"), len(raw)) for text, raw in zip(encoded, data)]
        decoded = subprocess.check_output(
            ["node", "--input-type=module", "-e", js],
            input=json.dumps(payloads).encode(), cwd=Path(__file__).resolve().parents[1],
        )
        self.assertEqual(decoded, b"".join(data))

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
            expected = {name: {} for name in lab.templates()}
            for sample in lab.samples():
                data = json.loads(gzip.decompress((site / f"{sample}.bin").read_bytes()))
                for name in lab.templates():
                    refs = encode_columns(lab.models(sample, name), expected[name])
                    self.assertEqual(data["refs"][name], refs)
            for name, bank in expected.items():
                self.assertEqual(gzip.decompress((site / f"{name}.bin").read_bytes()), pack_bank(bank))
            for html in (page, (site / "index.html").read_text()):
                self.assertNotIn('src="/lab.js"', html)
                self.assertNotIn('href="/lab.css"', html)
                self.assertNotIn('from "./', html)
                self.assertIn("new ResizeObserver", html)
