"""Produce immutable nested CNN training sets and one disjoint holdout on Sage."""
import argparse
import fcntl
import hashlib
import json
import os
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import cascade_hunters as ch
from cascade_hunters import _pseudo_set, _pseudoexp
from cascade_hunters._pseudo_set import LEVELS, PROFILES, params_for
from cascade_hunters._pseudoexp import Grid, make_pseudo

from scripts import cnn_bench
from scripts.cpu_distort import MAPS, THREAD_VARS

STAGES = (("holdout", 500, 501), ("A", 0, 5), ("B", 5, 50), ("C", 50, 500))
FIELDS = ("fft", "y", "class_id", "keys")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path, value, mutable=False):
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    if not mutable and path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Conflicting immutable file {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    temp = Path(f.name)
    temp.chmod(0o644 if mutable else 0o444)
    temp.replace(path)
    sync_dir(path.parent)


def jobs(start, stop):
    return [(i, r, min(r + 25, stop)) for i in range(MAPS) for r in range(start, stop, 25)]


def expected(i, start, stop, row):
    keys = np.array([(i, rep, j, k) for rep in range(start, stop)
                     for j in range(3) for k in range(4)], dtype=np.int64)
    y = np.tile([row[key] for key in cnn_bench.KEYS], (len(keys), 1))
    return dict(keys=keys, y=y, class_id=keys[:, 0].copy())


def spectra(row, keys):
    theory = ch.load_theory(row["name"])
    result = np.empty((len(keys), 188, 57), dtype=np.float32)
    for n, (i, rep, j, k) in enumerate(keys.tolist()):
        rng = np.random.default_rng([80331, i, rep, j, k])
        params = params_for(tuple(PROFILES.values())[k], tuple(LEVELS.values())[j],
                            rng, jitter=(.7, 1.3))
        sample = make_pseudo(theory, params, Grid.like(), rng, max_nu_gap=.151)
        result[n] = cnn_bench.spectrum(sample)
    return result


def checked_a(source, digest, arrays, i):
    path = source / "parallel" / f"{i:03}.npz"
    if sha(path) != digest:
        raise ValueError(f"Bad A archive {path}")
    with np.load(path, allow_pickle=False) as z:
        for name, values in (("seed", np.column_stack((np.full(60, 80331), arrays["keys"]))),
                             ("labels", arrays["y"]), ("group", arrays["class_id"])):
            if not np.array_equal(z[name], values):
                raise ValueError(f"Unexpected A {path}/{name}")
        return np.ascontiguousarray(z["fft"][:, 0])


def validate(folder, reference):
    digests = {}
    size = 0
    for key in FIELDS:
        path = folder / f"{key}.npy"
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if key == "fft":
            valid = (a.shape == (len(reference["keys"]), 188, 57) and
                     a.dtype == np.float32 and np.isfinite(a).all())
        else:
            b = reference[key]
            valid = a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        if not valid or not a.flags.c_contiguous:
            raise ValueError(f"Invalid array {path}")
        digests[key] = sha(path)
        size += path.stat().st_size
    return dict(sha256=digests, bytes=size, count=len(reference["keys"]))


def task(root, job, row, source, digest):
    i, start, stop = job
    name = f"m{i:02}_r{start:03}_{stop:03}"
    folder = root / "blocks" / name
    arrays = expected(i, start, stop, row)
    reused = folder.exists()
    if reused:
        meta = validate(folder, arrays)
        if json.loads((folder / "check.json").read_text()) != meta:
            raise ValueError(f"Corrupt block {folder}")
    else:
        temp = Path(tempfile.mkdtemp(dir=root / "blocks", prefix=".partial-"))
        fft = checked_a(source, digest, arrays, i) if digest else spectra(row, arrays["keys"])
        for key, a in dict(fft=fft, **arrays).items():
            with (temp / f"{key}.npy").open("xb") as f:
                np.save(f, a, allow_pickle=False)
                f.flush()
                os.fsync(f.fileno())
            (temp / f"{key}.npy").chmod(0o444)
        meta = validate(temp, arrays)
        publish(temp / "check.json", meta)
        temp.rename(folder)
        sync_dir(folder.parent)
    paths = {key: str((folder / f"{key}.npy").relative_to(root)) for key in FIELDS}
    return dict(**paths, **meta), reused, os.getpid()


def source_hashes(source):
    if not source:
        return {}
    audit = json.loads((source / "audit.json").read_text())
    manifest = source / "blocks.sha256"
    if not audit["exact"] or sha(manifest) != audit["manifest_sha256"]:
        raise ValueError("Missing trusted A audit")
    entries = {path: digest for digest, path in
               (line.split() for line in manifest.read_text().splitlines())}
    return {i: entries[f"parallel/{i:03}.npz"] for i in range(MAPS)}


def generate(root, source, workers):
    start_time = perf_counter()
    status = dict(state="running", started=now(), workers=workers, target=516000,
                  train_count=0, holdout_count=0, published=[], stages={}, reused_blocks=0)

    def update(**values):
        status.update(values, updated=now(), elapsed_s=perf_counter() - start_time)
        publish(root / "status.json", status, mutable=True)

    try:
        if any(os.environ.get(var) != "1" for var in THREAD_VARS):
            raise RuntimeError("Set BLAS and OMP thread limits to 1")
        data = Path(os.environ["CASCADE_HUNTERS_DATA"])
        if not data.is_absolute() or data.name != "cascade-hunters-1f0c22f":
            raise ValueError("Expected local cascade-hunters-1f0c22f")
        rows = ch.theory_index()
        if (len(rows), len(LEVELS), len(PROFILES)) != (86, 3, 4):
            raise ValueError("Wrong input grid")
        hashes = source_hashes(source)
        info = dict(version=1, seed=80331, data=data.name, rows=rows, levels=LEVELS,
                    level_order=list(LEVELS), profiles=list(PROFILES), targets=cnn_bench.KEYS,
                    numpy=np.__version__, scipy=scipy.__version__, python=sys.version,
                    inputs={p.name: sha(p) for p in sorted((data / "theory/ipt").glob("*.npz"))},
                    code={Path(m.__file__).name: sha(Path(m.__file__)) for m in
                          (ch.io, _pseudo_set, _pseudoexp, cnn_bench, sys.modules[__name__])})
        publish(root / "provenance.json", info)
        (root / "blocks").mkdir(exist_ok=True)
        records = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for stage, lo, hi in STAGES:
                t = perf_counter()
                grid = jobs(lo, hi)
                pids = set()
                update(stage=stage, blocks_done=0, blocks_total=len(grid))
                pending = {pool.submit(task, root, job, rows[job[0]], source,
                                       hashes.get(job[0]) if stage == "A" else None): job
                           for job in grid}
                try:
                    for n, future in enumerate(as_completed(pending), 1):
                        job = pending[future]
                        record, reused, pid = future.result()
                        records[job] = record
                        pids.add(pid)
                        status["reused_blocks"] += int(reused)
                        counter = "holdout_count" if stage == "holdout" else "train_count"
                        status[counter] += record["count"]
                        update(blocks_done=n)
                        if n % 25 == 0 or n == len(grid):
                            print(now(), stage, n, len(grid), status[counter], flush=True)
                except BaseException as exc:
                    update(state="error", error=repr(exc))
                    for future in pending:
                        future.cancel()
                    raise
                selected = sorted(job for job in records if lo <= job[1] < hi or
                                  (stage != "holdout" and job[1] < lo))
                blocks = [records[job] for job in selected]
                count = sum(b["count"] for b in blocks)
                total = (1 if stage == "holdout" else hi) * 12 * MAPS
                if count != total or len({b["keys"] for b in blocks}) != len(blocks):
                    raise ValueError("Incomplete stage")
                size = sum(b["bytes"] for b in blocks)
                publish(root / f"{stage}.json", dict(count=count, blocks=blocks, bytes=size))
                status["published"].append(stage)
                status["stages"][stage] = dict(count=count, bytes=size, seconds=perf_counter()-t,
                                               workers=len(pids), published=now(),
                                               manifest_sha256=sha(root / f"{stage}.json"))
                update()
                print(now(), stage, status["stages"][stage], flush=True)
        update(state="done")
    except BaseException as exc:
        update(state="error", error=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--audited-a", type=Path)
    parser.add_argument("--workers", type=int, default=16, choices=range(1, 17))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate(args.root, args.audited_a, args.workers)
