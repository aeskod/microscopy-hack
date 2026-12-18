"""Pack independent measurements and reuse Probe's physical templates on Linux."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from cascade_hunters._pseudoexp import Grid
from cascade_hunters.baseline import prep
from cascade_matcher import Matcher
from cascade_matcher.physical import (
    ENERGY_OFFSETS, SHIFT_MAX, SHIFT_STEP, TIP_SLOPES, PhysicalSearch,
    _gate_hypotheses, _nearest,
)
from contest100_cpu import CACHE, NAMES, OUT, freeze, read, require, sha


def pack(job):
    i, digest, fft = job
    path = CACHE / f"{i}.npz"
    require(sha(path) == digest, "measurement")
    with np.load(path, allow_pickle=False) as sample:
        image = sample["fft"]
        require(hashlib.sha256(image).hexdigest() == fft, "FFT")
        gate = sample["gate"]
        require(np.array_equal(gate, np.arange(gate[0], gate[-1]+1)), "gate")
        obs = prep(sample["didv"].astype(float), Grid.like("wong2020-low").bias).T
        obs -= obs.mean(axis=1, keepdims=True)
        return (int(gate[0]), int(gate[-1])), image, obs.astype(np.float32)


def paths(search, gate):
    offsets, slopes = np.array(list(product(ENERGY_OFFSETS, TIP_SLOPES))).T[:, :, None, None]
    groups = {}
    for i, cascade in enumerate(search.cascades):
        groups.setdefault(tuple(cascade.nu), []).append(i)
    for axis, indices in groups.items():
        _, filling = _gate_hypotheses(gate, axis[-1], True)
        nu = _nearest(np.asarray(axis), filling)
        shift = np.rint((offsets + slopes*filling)/SHIFT_STEP).astype(int)
        shift = np.clip(shift + SHIFT_MAX, 0, 2*SHIFT_MAX)
        pick = (nu * (2*SHIFT_MAX+1) + shift).reshape(-1, gate.size)
        yield indices, np.ascontiguousarray(pick.T, dtype=np.int16)


def prepare():
    old = Path(os.environ["OLD"])
    known = set(map(bytes, np.load(old / "cache/previous.npy", allow_pickle=False)))
    require(len(known) == 518292, "training and control")
    for i in range(500):
        block = old / f"outputs/contest100/gen{i:03}.json"
        known.update(bytes.fromhex(row[2]) for row in json.loads(block.read_text()))
    require(len(known) == 638292, "first series")
    jobs = read("gen", 500)
    fresh = {bytes.fromhex(row[2]) for row in jobs}
    require(len(fresh) == len(jobs) and fresh.isdisjoint(known), "overlap")
    images = np.lib.format.open_memmap(CACHE/"fft.npy", "w+", np.float32, (len(jobs),188,57))
    groups = {}
    with ProcessPoolExecutor(12) as pool:
        for i, (key, image, obs) in enumerate(pool.map(pack, jobs, chunksize=16)):
            images[i] = image
            groups.setdefault(key, []).append((i, obs))
    images.flush()
    freeze(OUT/"audit.json", dict(known=len(known), fresh=len(fresh), overlap=0,
                                 fft=hashlib.sha256(images).hexdigest()))
    search = PhysicalSearch(Matcher())
    require(list(search.matcher.names) == NAMES, "grid order")
    for warmth in range(3):
        matrix, power = search._bank(warmth, False, SHIFT_MAX)
        np.save(CACHE/f"matrix{warmth}.npy", matrix)
        np.save(CACHE/f"power{warmth}.npy", power)
    keys = sorted(groups, key=lambda k: -len(groups[k]))
    for j, (lo, hi) in enumerate(keys):
        ids, obs = zip(*groups.pop((lo, hi)))
        arrays = {}
        for k, (indices, pick) in enumerate(paths(search, np.arange(lo, hi+1))):
            arrays[f"ids{k}"] = indices
            arrays[f"paths{k}"] = pick
        np.savez(CACHE/f"group{j}.npz", ids=ids, obs=np.stack(obs), **arrays)
        print(j, lo, hi, len(ids), flush=True)
    freeze(OUT/"groups.json", keys)


if __name__ == "__main__":
    prepare()
