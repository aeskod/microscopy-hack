"""Write and verify an uncompressed NumPy checkpoint."""

from functools import lru_cache
from io import BytesIO
import sys
from struct import Struct
from zlib import crc32

import numpy as np


@lru_cache(maxsize=256)
def _array_header(dtype, shape):
    header = BytesIO()
    np.lib.format.write_array_header_1_0(header, {
        "descr": dtype.str,
        "fortran_order": False,
        "shape": shape,
    })
    return header.getvalue()


# ZIP32, stored entries only. The solver produces a few dozen small
# arrays per file. Keep CRCs and the central directory for np.load.
_LOCAL = Struct("<I5H3I2H")
_CENTRAL = Struct("<I6H3I5H2I")
_END = Struct("<I4H2IH")


def _archive(result):
    if len(result) >= 65535:
        raise ValueError("Too many checkpoint fields")
    chunks, directory = [], []
    offset = 0
    for field, value in result.items():
        name = (field + ".npy").encode("utf-8")
        if len(name) > 65535:
            raise ValueError("Checkpoint field name too long")
        array = np.asarray(value)
        if array.flags.c_contiguous and array.dtype.kind in "biufcSU" and array.dtype.metadata is None:
            header = _array_header(array.dtype, array.shape)
            raw = memoryview(array).cast("B") if array.nbytes else b""
        else:
            buffer = BytesIO()
            np.lib.format.write_array(buffer, array, allow_pickle=False)
            header, raw = b"", buffer.getvalue()
        size = len(header) + len(raw)
        if offset + _LOCAL.size + len(name) + size >= 2**32 - 1:
            raise ValueError("Checkpoint exceeds ZIP32 capacity")
        # Version 2.0, UTF-8 names, no compression, 1980-01-01 DOS date.
        fields = (20, 0x800, 0, 0, 33, crc32(raw, crc32(header)), size, size, len(name), 0)
        chunks.extend((_LOCAL.pack(0x04034b50, *fields), name, header, raw))
        directory.extend((_CENTRAL.pack(0x02014b50, 20, *fields, 0, 0, 0, 0, offset), name))
        offset += _LOCAL.size + len(name) + size
    index = b"".join(directory)
    end = _END.pack(0x06054b50, 0, 0, len(result), len(result), len(index), offset, 0)
    return b"".join((*chunks, index, end))


def write_point(path, target, result):
    """Save a new checkpoint, confirm its bytes and report numerical success."""
    content = _archive(result)
    with path.open("x+b") as stream:
        stream.write(content)
        stream.seek(0)
        # Check the exact archive, including its central directory and metadata.
        # The same buffered descriptor flushes on seek before the readback.
        if stream.read(len(content) + 1) != content:
            raise OSError(f"Checkpoint verification failed: {path}")
    if (bool(result["converged"]) and abs(float(result["nu"]) - target) < 1e-4
            and all(np.isfinite(result[key]).all() for key in ("sig", "dm", "Gloc", "hist"))):
        return True
    print(f"Unconverged or invalid result: {path}", file=sys.stderr)
    return False
