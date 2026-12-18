"""Audit all persisted bytes against a live CPU call to the original cnn_bench.dataset."""
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import cnn_bench
from scripts.cpu_distort import MAPS, PER_MAP, TOTAL


def same(actual, expected, where):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"{where}: {a.shape} {a.dtype} vs {b.shape} {b.dtype}")
    if a.tobytes() != b.tobytes():
        x, y = a.tobytes(), b.tobytes()
        pos = next(i for i, (u, v) in enumerate(zip(x, y)) if u != v)
        raise ValueError(f"{where}: different byte at {pos}")


def check_block(block, i):
    start = i * PER_MAP
    same(block["index"], np.arange(start, start + PER_MAP), f"{i}/index")
    offsets = block["offsets"]
    if (offsets.shape != (PER_MAP + 1,) or offsets[0] != 0 or
            np.any(np.diff(offsets) <= 0) or offsets[-1] != len(block["gate"])):
        raise ValueError(f"{i}/offsets")
    for key in ("didv", "current"):
        if block[key].shape != (188, offsets[-1]):
            raise ValueError(f"{i}/{key}")
    if block["nu_true"].shape != block["gate"].shape:
        raise ValueError(f"{i}/nu_true")
    for key, value in block.items():
        if value.dtype.kind == "f" and not np.isfinite(value).all():
            raise ValueError(f"{i}/{key} nonfinite")


def read_block(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def verify(root):
    runs = ("serial", "parallel", "reverse")
    names = [f"{i:03}.npz" for i in range(MAPS)]
    for run in runs:
        if sorted(p.name for p in (root / run).glob("*.npz")) != names:
            raise ValueError(f"{run}: missing or unexpected files")
    hashes = {}
    fields = {}
    widths = set()
    ids = set()
    seeds = set()
    for i, name in enumerate(names):
        data = (root / runs[0] / name).read_bytes()
        block = read_block(root / runs[0] / name)
        check_block(block, i)
        widths.update(map(int, np.diff(block["offsets"])))
        ids.update(block["uid"])
        seeds.update(map(tuple, block["seed"]))
        for key, value in block.items():
            digest = fields.setdefault(key, hashlib.sha256())
            digest.update(str((value.dtype.str, value.shape)).encode() + b"\0")
            digest.update(value.tobytes())
        for run in runs:
            path = root / run / name
            other = path.read_bytes()
            hashes[f"{run}/{name}"] = hashlib.sha256(other).hexdigest()
            if other != data:
                candidate = read_block(path)
                for key, value in block.items():
                    same(candidate[key], value, f"{run}/{i}/{key}")
                raise ValueError(f"{path}: archive differs")
    if len(ids) != TOTAL or len(seeds) != TOTAL:
        raise ValueError("Missing or duplicate IDs or seeds")
    manifest = "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items()))
    (root / "blocks.sha256").write_text(manifest)
    print("All three archives identical, checking original dataset", flush=True)

    spectrum = cnn_bench.spectrum
    default_rng = np.random.default_rng
    observed = []
    count = 0
    current = None

    def track_rng(seed=None):
        if isinstance(seed, list) and len(seed) == 5:
            observed.append(seed.copy())
        return default_rng(seed)

    def capture(sample):
        nonlocal current, count
        index = count
        count += 1
        if index >= TOTAL:
            return spectrum(sample)
        i, n = divmod(index, PER_MAP)
        if n == 0:
            current = read_block(root / "serial" / names[i])
        lo, hi = current["offsets"][n:n+2]
        truth = sample["truth"]
        keys = sorted(truth["params"])
        same(current["seed"][n], observed[index], f"{index}/seed")
        same(current["bias"][n], sample["bias"], f"{index}/bias")
        same(current["gate"][lo:hi], sample["gate"], f"{index}/gate")
        for key in ("current", "didv"):
            same(current[key][:, lo:hi], sample[key], f"{index}/{key}")
        same(current["param_keys"], keys, f"{index}/param_keys")
        same(current["params"][n], [truth["params"][k] for k in keys], f"{index}/params")
        same(current["nu_true"][lo:hi], truth["nu_true"], f"{index}/nu_true")
        same(current["max_nu_gap"][n], truth["max_nu_gap"], f"{index}/max_nu_gap")
        if (json.loads(current["glitches"][n]) != truth["glitch_columns"] or
                current["uid"][n].split("/")[0] != truth["source"]["name"]):
            raise ValueError(f"{index}/truth")
        return spectrum(sample)

    with patch.object(cnn_bench, "spectrum", capture), patch.object(np.random, "default_rng", track_rng):
        images, labels, groups, parts, uids = cnn_bench.dataset()
    if count != TOTAL + 60 or len(observed) != TOTAL or images.shape != (count, 1, 188, 57):
        raise ValueError("Unexpected dataset size")
    for i, name in enumerate(names):
        block = read_block(root / "serial" / name)
        sl = slice(i * PER_MAP, (i + 1) * PER_MAP)
        for key, array in (("fft", images), ("labels", labels), ("group", groups),
                           ("part", parts), ("uid", uids)):
            same(block[key], array[sl], f"{i}/{key}")
    result = dict(samples=TOTAL, unique_ids=len(ids), unique_seeds=len(seeds),
                  train=int(np.sum(parts == "train")), new=int(np.sum(parts == "new")),
                  gate_widths=sorted(widths), fft_shape=images[:TOTAL].shape,
                  fft_dtype=str(images.dtype), runs=runs, exact=True,
                  manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
                  sha256={k: d.hexdigest() for k, d in fields.items()})
    (root / "audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
