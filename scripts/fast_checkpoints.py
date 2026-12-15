"""Buffered NPZ input and direct file writes for independent filling sweeps."""

from functools import lru_cache
from io import BytesIO
from math import prod
import os
import sys
from zipfile import ZipFile
from zlib import crc32

import numpy as np

if __package__:
    from .checkpoints import _CENTRAL, _END, _LOCAL, _archive, write_point as _portable_write_point
else:
    from checkpoints import _CENTRAL, _END, _LOCAL, _archive, write_point as _portable_write_point


_SEED_FIELDS = ("converged", "nu", "w", "dm", "sig", "mu")
_MEMBERS = {name.encode() + b".npy": name for name in _SEED_FIELDS}


@lru_cache(maxsize=128)
def _metadata(header):
    stream = BytesIO(header)
    version = np.lib.format.read_magic(stream)
    reader = {(1, 0): np.lib.format.read_array_header_1_0,
              (2, 0): np.lib.format.read_array_header_2_0}[version]
    shape, fortran_order, dtype = reader(stream)
    if dtype.hasobject:
        raise ValueError("Object arrays cannot be loaded from checkpoints")
    return shape, "F" if fortran_order else "C", dtype


def _array(payload, key):
    version = bytes(payload[6:8])
    if version == b"\x01\x00":
        start = 10
    elif version == b"\x02\x00":
        start = 12
    else:
        return np.load(BytesIO(payload), allow_pickle=False)
    offset = start + int.from_bytes(payload[8:start], "little")
    if offset > len(payload) or offset - start > 10_000:
        raise ValueError(f"Invalid NPY header for checkpoint field {key!r}")
    shape, order, dtype = _metadata(bytes(payload[:offset]))
    if len(payload) - offset != prod(shape) * dtype.itemsize:
        raise ValueError(f"Invalid NPY payload size for checkpoint field {key!r}")
    return np.ndarray(shape, dtype=dtype, buffer=payload, offset=offset, order=order)


def _stored_members(fd):
    """Find the seed entries in common uncompressed ZIP32 checkpoints."""
    length = os.fstat(fd).st_size
    tail_offset = max(0, length - 4096)
    tail = os.pread(fd, length - tail_offset, tail_offset)
    end = len(tail) - _END.size
    if end < 0:
        return None
    signature, disk, start_disk, on_disk, count, size, start, comment = _END.unpack_from(tail, end)
    directory = start - tail_offset
    if (signature != 0x06054B50 or disk or start_disk or on_disk != count or comment
            or directory < 0 or directory + size != end):
        return None
    entries = {}
    for _ in range(count):
        if directory + _CENTRAL.size > end:
            return None
        (signature, _, _, flags, method, _, _, checksum, stored, logical,
         name_size, extra_size, comment_size, split, _, _, position) = _CENTRAL.unpack_from(tail, directory)
        name_start = directory + _CENTRAL.size
        directory = name_start + name_size + extra_size + comment_size
        if signature != 0x02014B50 or directory > end or position >= start or split:
            return None
        name = tail[name_start:name_start + name_size]
        if name not in _MEMBERS:
            continue
        if flags & ~0x800 or method or stored != logical or name in entries:
            return None
        entries[name] = (position, stored, checksum)
    if directory != end or len(entries) != len(_MEMBERS):
        return None

    # NumPy checkpoints normally place the large unneeded spectra between
    # the starting arrays and the final convergence flag.
    prefix = memoryview(os.pread(fd, min(length, 96 * 1024), 0))
    tail = memoryview(tail)
    result = {}
    for name, (position, stored, checksum) in entries.items():
        if position + _LOCAL.size > start:
            return None
        if position >= tail_offset:
            buffer, at = tail, position - tail_offset
        elif position + _LOCAL.size <= len(prefix):
            buffer, at = prefix, position
        else:
            return None
        (signature, _, flags, method, _, _, _, _, _, name_size, extra_size) = _LOCAL.unpack_from(buffer, at)
        name_start = at + _LOCAL.size
        data_start = name_start + name_size + extra_size
        data_end = data_start + stored
        if (signature != 0x04034B50 or flags & ~0x800 or method or data_end > len(buffer)
                or position + data_end - at > start or buffer[name_start:name_start + name_size] != name):
            return None
        payload = buffer[data_start:data_end]
        if crc32(payload) != checksum:
            return None
        result[_MEMBERS[name]] = payload
    return result


def _seed_fields(path):
    # Use the standard ZIP reader for compressed and other archive layouts.
    with path.open("rb") as stream:
        if hasattr(os, "pread"):
            payloads = _stored_members(stream.fileno())
            if payloads is not None:
                return {name: _array(payloads[name], name) for name in _SEED_FIELDS}
        with ZipFile(stream) as archive:
            return {name: _array(archive.read(name + ".npy"), name) for name in _SEED_FIELDS}


def load_seeds(directory, targets):
    """Load read-only initial arrays in the same order as the requested fillings."""
    seeds = []
    for target in targets:
        path = directory / f"nu_{target:+.2f}.npz"
        seed = _seed_fields(path)
        converged, nu = seed.pop("converged"), seed.pop("nu")
        if converged.ndim or nu.ndim or not bool(converged) or not abs(float(nu) - target) < 1e-4:
            raise ValueError(f"Invalid starting point for {target:+.2f}: {path}")
        w, dm, sig, mu = seed.values()
        if (w.ndim != 1 or sig.shape != w.shape or dm.shape != (12, 12) or mu.ndim
                or not all(np.isfinite(array).all() for array in seed.values())):
            raise ValueError(f"Invalid starting arrays for {target:+.2f}: {path}")
        seeds.append(seed)
    return seeds


def write_point(path, target, result):
    """Write and verify a new archive with unbuffered positional readback."""
    if not hasattr(os, "pread"):
        return _portable_write_point(path, target, result)
    content = _archive(result)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        remaining = memoryview(content)
        while remaining:
            count = os.write(fd, remaining)
            if count <= 0:
                raise OSError(f"Incomplete checkpoint write: {path}")
            remaining = remaining[count:]
        if os.pread(fd, len(content) + 1, 0) != content:
            raise OSError(f"Checkpoint verification failed: {path}")
    finally:
        os.close(fd)
    if (bool(result["converged"]) and abs(float(result["nu"]) - target) < 1e-4
            and all(np.isfinite(result[key]).all() for key in ("sig", "dm", "Gloc", "hist"))):
        return True
    print(f"Unconverged or invalid result: {path}", file=sys.stderr)
    return False
