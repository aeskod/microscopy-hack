import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import download_data as download


class DownloadTests(unittest.TestCase):
    def test_check_detects_replaced_and_extra_files_but_ignores_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = root / "pseudo/test/pe_1223/didv.npy"
            sample.parent.mkdir(parents=True)
            sample.write_bytes(b"new")
            with patch.object(download, "SNAPSHOT_SHA256", download.snapshot_digest(root)):
                (root / ".cache").mkdir()
                (root / ".cache/metadata").touch()
                download.verify_snapshot(root)
                sample.write_bytes(b"old")
                with self.assertRaises(ValueError):
                    download.verify_snapshot(root)
                sample.write_bytes(b"new")
                (root / "stale.csv").touch()
                with self.assertRaises(ValueError):
                    download.verify_snapshot(root)

    def test_download_pinned_revision_once_and_reject_partial_result(self):
        self.assertEqual(download.DATA.name, f"cascade-hunters-{download.REVISION[:7]}")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "README.md"
            marker.touch()
            expected = download.snapshot_digest(root)
            marker.unlink()
            with (patch.object(download, "DATA", root),
                  patch.object(download, "SNAPSHOT_SHA256", expected),
                  patch.object(download, "snapshot_download") as fetch):
                with self.assertRaisesRegex(SystemExit, download.REVISION):
                    download.main()
                self.assertEqual(fetch.call_args.kwargs["revision"], download.REVISION)
                self.assertEqual(fetch.call_args.kwargs["local_dir"], root)
                marker.touch()
                download.main()
                fetch.assert_called_once()
