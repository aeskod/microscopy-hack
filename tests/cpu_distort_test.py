import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import cascade_hunters as ch

from scripts.cpu_distort import TOTAL, coordinates, generate_block
from scripts.cpu_distort_verify import check_block, read_block, same


class CPUReplayTests(unittest.TestCase):
    def test_coordinates(self):
        expected = [[80331, i, rep, j, k] for i in range(86) for rep in range(5)
                    for j in range(3) for k in range(4)]
        self.assertEqual([coordinates(n) for n in range(TOTAL)], expected)
        for index in (-1, TOTAL):
            with self.assertRaises(ValueError):
                coordinates(index)

    def test_exact_comparison(self):
        for value in (-0., np.float32(0.), [0.], np.nextafter(0., 1.)):
            with self.assertRaises(ValueError):
                same(0., value, "bit check")

    def test_duplicate_and_missing_offsets(self):
        block = dict(index=np.arange(60), offsets=np.arange(61))
        block["index"][1] = 0
        with self.assertRaisesRegex(ValueError, "index"):
            check_block(block, 0)
        block["index"][1] = 1
        block["offsets"][1] = 0
        with self.assertRaisesRegex(ValueError, "offsets"):
            check_block(block, 0)

    def test_real_block(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            row = ch.theory_index()[1]
            generate_block(out, 1, row)
            block = read_block(out / "001.npz")
        check_block(block, 1)
        self.assertGreater(len(set(np.diff(block["offsets"]))), 1)
        self.assertEqual(block["part"].tolist(), ["train"] * 48 + ["new"] * 12)
        self.assertEqual(block["fft"].shape, (60, 1, 188, 57))
        self.assertEqual(block["fft"].dtype, np.float32)
        self.assertEqual(block["uid"][-1], row["name"] + "/4/hard/mixed")
        self.assertEqual(block["seed"][0].tolist(), [80331, 1, 0, 0, 0])
        for key in ("bias", "gate", "current", "didv", "params", "labels"):
            self.assertEqual(block[key].dtype, np.float64)

