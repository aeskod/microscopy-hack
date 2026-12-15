"""Optional Linux C++ NPZ writer, with the portable Python implementation as fallback."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .checkpoints import _array_header
    from .fast_checkpoints import write_point as portable_write
else:
    from checkpoints import _array_header
    from fast_checkpoints import write_point as portable_write


@lru_cache(maxsize=1)
def native_writer():
    compiler = shutil.which("c++")
    if not sys.platform.startswith("linux") or not compiler:
        return None
    source = Path(__file__).with_name("npz_writer.cpp")
    # Load only a library built from this checkout in a private directory.
    try:
        with TemporaryDirectory() as tmp:
            lib = Path(tmp) / "npz_writer.so"
            subprocess.run([compiler, "-std=c++17", "-O3", "-fPIC", "-shared", str(source),
                            "-o", str(lib), "-lz"], check=True, capture_output=True, timeout=30)
            save = ct.CDLL(str(lib)).save_npz
    except (OSError, subprocess.SubprocessError):
        return None
    save.argtypes = [ct.c_char_p, ct.c_size_t, ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_size_t)]
    save.restype = ct.c_int
    return save


def write_point(path, target, result):
    save = native_writer()
    if save is None:
        return portable_write(path, target, result)
    parts, sizes = [], []
    for name, value in result.items():
        a = np.asarray(value)
        if a.dtype.kind not in "biufcSU" or a.dtype.metadata or "\x00" in name:
            return portable_write(path, target, result)
        header = _array_header(a.dtype, a.shape)
        parts.extend(((name + ".npy").encode(), header, a.tobytes()))
        sizes.extend((len(header), a.nbytes))
    filename = os.fsencode(path)
    if b"\0" in filename:
        raise ValueError("Embedded null byte in checkpoint path")
    error = save(filename, len(result), (ct.c_char_p * len(parts))(*parts), (ct.c_size_t * len(sizes))(*sizes))
    if error:
        raise OSError(error, os.strerror(error), path)
    return (bool(result["converged"]) and abs(float(result["nu"]) - target) < 1e-4
            and all(np.isfinite(result[key]).all() for key in ("sig", "dm", "Gloc", "hist")))
