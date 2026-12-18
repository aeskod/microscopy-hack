"""Чтение неизменяемых блоков и проверка вложенности по ключам и FFT."""
import hashlib
import json
import time
from pathlib import Path

import cascade_hunters as ch
import numpy as np
from cascade_hunters._pseudo_set import LEVELS, PROFILES

from cnn_bench import KEYS, spectrum

REPS = {"holdout": (500, 501), "A": (0, 5), "B": (0, 50), "C": (0, 500)}
SHAPE = (188, 57)


def require(check, message):
    if not check:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def hashes(images):
    return [hashlib.sha256(row).digest() for row in images]


def reference():
    index = ch.theory_index()
    grid = np.array([[row[k] for k in KEYS] for row in index])
    require(len(index) == len(np.unique(grid, axis=0)) == 86, "theory_index")
    require(len(LEVELS) == 3 and len(PROFILES) == 4, "profile count")
    answers = ch.dev_answers()
    ids = sorted(answers)
    require(len(ids) == 60 and ids == sorted(ch.pseudo_ids("dev")), "dev ids")
    names = [r["name"] for r in index]
    groups = np.array([names.index(answers[uid]["cascade"]) for uid in ids])
    np.testing.assert_array_equal(grid[groups], [[answers[u][k] for k in KEYS] for u in ids])
    x = np.stack([spectrum(ch.load_pseudo(u, "dev")) for u in ids])
    require(len(set(hashes(x))) == 60, "dev duplicates")
    return grid, x, groups, ids, [answers[u]["level"] for u in ids]


def load_array(root, block, key):
    path = (root / block[key]).resolve(strict=True)
    require(path.is_relative_to(root) and path.suffix == ".npy", str(path))
    expected = block.get("sha256", {}).get(key)
    if expected:
        require(sha(path) == expected, f"Checksum {path}")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def key_indices(keys, low, high):
    require(keys.dtype.kind in "iu" and keys.ndim == 2 and keys.shape[1] == 4, "keys")
    indices = np.ravel_multi_index(keys.T, (86, 501, 3, 4))
    require(((keys[:, 1] >= low) & (keys[:, 1] < high)).all(), "rep")
    require(len(np.unique(indices)) == len(indices), "duplicate keys")
    return indices


def validate_hashes(indices, x, previous, forbidden):
    digests = hashes(x)
    require(len(set(digests)) == len(x), "duplicate FFT")
    require(forbidden.isdisjoint(digests), "FFT leakage")
    by_key = dict(zip(indices.tolist(), digests, strict=True))
    require(previous.items() <= by_key.items(), "changed nested sample")
    return by_key


def read(root, stage, grid, previous, forbidden, out):
    root = Path(root).resolve()
    path = root / f"{stage}.json"
    while not path.exists():
        print("Waiting", stage, (root / "status.json").read_text()[-400:], flush=True)
        time.sleep(30)
    data = json.loads(path.read_text())
    digest = sha(path)
    status = json.loads((root / "status.json").read_text())
    info = status.get("stages", {}).get(stage, {})
    require(info.get("manifest_sha256", digest) == digest, "manifest checksum")
    low, high = REPS[stage]
    n = (high-low) * 86 * 12
    require(data["count"] == n, stage)
    x = np.empty((n, *SHAPE), np.float32)
    keys = np.empty((n, 4), np.int64)
    start = 0
    for block in data["blocks"]:
        a, y, c, key = (load_array(root, block, name) for name in ("fft", "y", "class_id", "keys"))
        m = len(a)
        require(a.shape == (m, *SHAPE) and a.dtype == np.float32 and np.isfinite(a).all(), "fft")
        require(c.shape == (m,) and c.dtype.kind in "iu" and key.shape == (m, 4), "class")
        require(key.dtype.kind in "iu" and np.array_equal(c, key[:, 0]), "label index")
        require(((c >= 0) & (c < 86)).all() and y.shape == (m, 3), "labels")
        np.testing.assert_allclose(y, grid[c], rtol=0, atol=1e-7)
        x[start:start+m], keys[start:start+m] = a, key
        start += m
    require(start == n, "row count")
    indices = key_indices(keys, low, high)
    by_key = validate_hashes(indices, x, previous, forbidden)
    record = dict(manifest=digest, count=n, unique=len(by_key), nested=len(previous),
                  inputs=hashlib.sha256(x).hexdigest(), keys=hashlib.sha256(keys).hexdigest())
    target = out / f"data-{stage}.json"
    if target.exists():
        require(json.loads(target.read_text()) == record, "data changed on restart")
    target.write_text(json.dumps(record, indent=2))
    print(stage, record, flush=True)
    return x, keys, by_key
