"""Blockwise CPU replay of the 86 training maps in cnn_bench.dataset()."""
import argparse
import json
import os
import resource
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import cascade_hunters as ch
from cascade_hunters._pseudo_set import LEVELS, PROFILES, params_for
from cascade_hunters._pseudoexp import Grid, make_pseudo

from scripts import cnn_bench

MAPS = 86
PER_MAP = 60
TOTAL = MAPS * PER_MAP
THREAD_VARS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
               "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def coordinates(index):
    if not 0 <= index < TOTAL:
        raise ValueError(index)
    i, local = divmod(index, PER_MAP)
    rep, slot = divmod(local, 12)
    j, k = divmod(slot, 4)
    return [80331, i, rep, j, k]


def generate_block(out, i, row):
    """Write one independent block, retaining all original, variable-width Gate columns."""
    name = row["name"]
    theory = ch.load_theory(name)
    seeds, ids, parts, images, samples = [], [], [], [], []
    indices = np.arange(i * PER_MAP, (i + 1) * PER_MAP)
    for index in indices:
        seed = coordinates(int(index))
        _, _, rep, j, k = seed
        level = tuple(LEVELS)[j]
        profile = tuple(PROFILES)[k]
        rng = np.random.default_rng(seed)
        params = params_for(PROFILES[profile], LEVELS[level], rng, jitter=(.7, 1.3))
        sample = make_pseudo(theory, params, Grid.like(), rng, max_nu_gap=.151)
        samples.append(sample)
        images.append(cnn_bench.spectrum(sample))
        seeds.append(seed)
        ids.append(f"{name}/{rep}/{level}/{profile}")
        parts.append("train" if rep < 4 else "new")

    truth = [s["truth"] for s in samples]
    keys = sorted(truth[0]["params"])
    widths = [len(s["gate"]) for s in samples]
    labels = [row[key] for key in cnn_bench.KEYS]
    path = out / f"{i:03}.npz"
    temp = path.with_suffix(".tmp")
    with temp.open("xb") as f:
        np.savez(f, index=indices, seed=seeds, uid=ids, part=parts,
                 group=np.full(PER_MAP, i), labels=np.tile(labels, (PER_MAP, 1)),
                 offsets=np.cumsum([0, *widths]),
                 bias=np.stack([s["bias"] for s in samples]),
                 gate=np.concatenate([s["gate"] for s in samples]),
                 didv=np.concatenate([s["didv"] for s in samples], axis=1),
                 current=np.concatenate([s["current"] for s in samples], axis=1),
                 param_keys=keys, params=[[t["params"][key] for key in keys] for t in truth],
                 nu_true=np.concatenate([t["nu_true"] for t in truth]),
                 glitches=[json.dumps(t["glitch_columns"]) for t in truth],
                 max_nu_gap=[t["max_nu_gap"] for t in truth],
                 fft=np.stack(images)[:, None])
        f.flush()
        os.fsync(f.fileno())
    temp.rename(path)
    return dict(block=i, pid=os.getpid(), threads=len(os.listdir("/proc/self/task")),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run(out, workers, reverse=False):
    if any(os.environ.get(key) != "1" for key in THREAD_VARS):
        raise RuntimeError(f"Set each thread limit to 1 before starting Python: {THREAD_VARS}")
    if not Path(os.environ["CASCADE_HUNTERS_DATA"]).is_absolute():
        raise ValueError("Absolute local data path required")
    out.mkdir()
    start = perf_counter()
    rows = ch.theory_index()
    if (len(rows), len(LEVELS), len(PROFILES)) != (MAPS, 3, 4):
        raise ValueError("Unexpected dataset dimensions")
    jobs = list(enumerate(rows))
    if reverse:
        jobs.reverse()
    stats = []

    def record(item):
        stats.append(item)
        print(item["block"], item["pid"], round(perf_counter() - start, 4), flush=True)

    if workers == 1:
        for i, row in jobs:
            record(generate_block(out, i, row))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(generate_block, out, i, row) for i, row in jobs]
            for future in as_completed(futures):
                record(future.result())
    directory = os.open(out, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    elapsed = perf_counter() - start
    size = sum(p.stat().st_size for p in out.glob("*.npz"))
    if (sorted(s["block"] for s in stats) != list(range(MAPS)) or
            len({s["pid"] for s in stats}) != workers or max(s["threads"] for s in stats) != 1):
        raise RuntimeError("Unexpected blocks, workers or thread count")
    result = dict(seconds=elapsed, workers=workers, reverse=reverse, bytes=size,
                  samples_s=TOTAL / elapsed, MiB_s=size / 2**20 / elapsed,
                  peak_worker_MiB=max(s["rss_kib"] for s in stats) / 1024,
                  blocks=stats)
    (out / "timing.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, MAPS + 1), default=16)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    run(args.out, args.workers, args.reverse)
