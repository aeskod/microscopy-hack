"""Verify independent sweep checkpoints against NumPy's NPZ implementation."""

import os
from pathlib import Path
from struct import unpack
import tempfile
import unittest
from unittest.mock import patch
from zipfile import BadZipFile, ZipFile

import numpy as np

from scripts.fast_checkpoints import load_seeds, write_point


def point(nu):
    return dict(nu=nu, converged=True, w=np.arange(3, dtype=">f8"), mu=1., dm=np.eye(12),
                sig=np.full(3, -1j), Gloc=np.zeros((3, 12), order="F"), hist=np.zeros((4, 10)))


class FastCheckpointTests(unittest.TestCase):
    def test_seed_order_and_numpy_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            first, second = point(.1), point(.2)
            np.savez(directory / "nu_+0.10.npz", **first)
            path = directory / "nu_+0.20.npz"
            self.assertTrue(write_point(path, .2, second))
            with ZipFile(path) as archive, np.load(path, allow_pickle=False) as saved:
                self.assertIsNone(archive.testzip())
                self.assertEqual(set(saved.files), set(second))
                for key in saved.files:
                    np.testing.assert_array_equal(saved[key], second[key], strict=True)
            with self.assertRaises(FileExistsError):
                write_point(path, .2, second)

            seeds = load_seeds(directory, (.2, .1))
            for seed, expected in zip(seeds, (second, first)):
                for key in ("w", "sig", "dm", "mu"):
                    np.testing.assert_array_equal(seed[key], expected[key], strict=True)
                    self.assertFalse(seed[key].flags.writeable)

    def test_invalid_and_object_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "nu_+0.10.npz"
            for changes in ({"converged": False}, {"nu": .2}, {"mu": np.nan},
                            {"sig": np.array([{}], dtype=object)}, {"dm": np.eye(2)}):
                with self.subTest(changes=changes):
                    np.savez(path, **(point(.1) | changes))
                    with self.assertRaises(ValueError):
                        load_seeds(directory, (.1,))
            with self.assertRaisesRegex(ValueError, "Object arrays"):
                write_point(directory / "rejected.npz", .1, point(.1) | {"value": np.array({})})
            self.assertFalse((directory / "rejected.npz").exists())

    def test_compressed_seed_and_corrupt_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "nu_+0.10.npz"
            np.savez_compressed(path, **point(.1))
            seed, = load_seeds(directory, (.1,))
            np.testing.assert_array_equal(seed["sig"], point(.1)["sig"])
            np.savez(path, **point(.1))
            with ZipFile(path) as archive:
                start = archive.getinfo("sig.npy").header_offset
                size = archive.getinfo("sig.npy").file_size
            with path.open("r+b") as file:
                file.seek(start + 26)
                name_size, extra_size = unpack("<HH", file.read(4))
                file.seek(start + 30 + name_size + extra_size + size - 1)
                file.write(b"\xff")
            with self.assertRaisesRegex(BadZipFile, "CRC"):
                load_seeds(directory, (.1,))

    @unittest.skipUnless(hasattr(os, "pread"), "requires positional reads")
    def test_bad_readback_fails(self):
        with tempfile.TemporaryDirectory() as tmp, patch("scripts.fast_checkpoints.os.pread", return_value=b""):
            with self.assertRaisesRegex(OSError, "verification failed"):
                write_point(Path(tmp) / "nu_+0.10.npz", .1, point(.1))
