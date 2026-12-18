"""Check the pinned snapshot before loading maps or invoking the solver."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import check_setup


class TestCheckSetup(unittest.TestCase):
    def test_rejects_mixed_snapshot_even_with_correct_counts(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, CASCADE_HUNTERS_DATA=directory):
            with (
                patch.object(check_setup.ch, "pseudo_ids", side_effect=[range(60), range(240)]),
                patch.object(check_setup, "verify_snapshot", side_effect=ValueError("wrong snapshot")) as verify,
                patch.object(check_setup.ch, "theory_index") as theory,
                self.assertRaisesRegex(SystemExit, "wrong snapshot"),
            ):
                check_setup.main()
            verify.assert_called_once_with(Path(directory).resolve())
            theory.assert_not_called()

    def test_rejects_stale_ids_before_loading_maps(self):
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, CASCADE_HUNTERS_DATA=""),
            patch.object(check_setup, "DATA", Path(directory)),
            patch.object(check_setup.ch, "pseudo_ids", side_effect=[range(60), range(241)]),
            patch.object(check_setup, "verify_snapshot") as verify,
            self.assertRaisesRegex(SystemExit, "Expected 240 test pseudo-experiments, found 241"),
        ):
            check_setup.main()
        verify.assert_not_called()

    def test_panel_distribution_matters_even_at_twenty_panels(self):
        panels = {name: range(n) for name, n in check_setup.PANEL_COUNTS.items()}
        self.assertEqual(len(panels), 7)
        self.assertEqual(sum(map(len, panels.values())), 20)
        check_setup.check_panel_counts(panels)
        panels.update(xiao2026=range(5), yu2022=range(4))
        with self.assertRaisesRegex(SystemExit, "panels per dataset"):
            check_setup.check_panel_counts(panels)
