"""Check NumPy compatibility and failure handling without a CUDA runtime."""

from contextlib import redirect_stderr
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from zipfile import ZIP_STORED, ZipFile

import numpy as np


from scripts import checkpoints


def result():
    return dict(
        converged=True, nu=.2, sig=np.array([-1j, -.5j]), dm=np.eye(2, dtype=">f8"),
        Gloc=np.asfortranarray(np.arange(12).reshape(3, 4) - 1j), hist=np.array([[1., 2.]]),
        label="фаза α", empty=np.empty((0, 2), dtype=np.int64),
    )


class CheckpointTests(unittest.TestCase):
    def test_round_trip_and_exclusive_creation(self):
        data = result()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "point.npz"
            self.assertTrue(checkpoints.write_point(path, .2, data))
            with np.load(path) as saved, ZipFile(path) as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(set(saved.files), set(data))
                self.assertTrue(all(item.compress_type == ZIP_STORED for item in archive.infolist()))
                for field, value in data.items():
                    self.assertEqual(saved[field].dtype, np.asarray(value).dtype)
                    np.testing.assert_array_equal(saved[field], value)
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                checkpoints.write_point(path, .2, data | {"mu": 1.})
            self.assertEqual(path.read_bytes(), original)

    def test_bad_solution_is_saved_and_reported(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()):
            for i, invalid in enumerate(({"nu": .3}, {"converged": False}, {"Gloc": np.nan})):
                with self.subTest(invalid=invalid):
                    path = Path(tmp) / f"point-{i}.npz"
                    self.assertFalse(checkpoints.write_point(path, .2, result() | invalid))
                    with np.load(path) as saved:
                        for field, value in invalid.items():
                            np.testing.assert_array_equal(saved[field], value)

    def test_failed_readback_and_object_rejection(self):
        class TruncatedReadback(BytesIO):
            def read(self, size=-1):
                return super().read(size)[:-1]

        path = Mock()
        path.open.return_value = TruncatedReadback()
        with self.assertRaisesRegex(OSError, "verification failed"):
            checkpoints.write_point(path, .2, result())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "point.npz"
            with self.assertRaisesRegex(ValueError, "Object arrays"):
                checkpoints.write_point(path, .2, result() | {"unexpected": np.array([{}], dtype=object)})
            self.assertFalse(path.exists())
