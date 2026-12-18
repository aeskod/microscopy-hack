"""Независимая сверка состава, seed, старых входов и данных масштабирования."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import cascade_hunters as ch
from cascade_hunters._pseudo_set import LEVELS, PROFILES
from cascade_matcher.benchmark import synthetic_cases
from cnn_bench import spectrum
from cnn_scale_data import hashes, load_array, require, sha
from contest100_cpu import CACHE, NAMES, OUT, freeze, read


def check_plan():
    full = json.loads((OUT/"plan500.json").read_text())
    short = json.loads((OUT/"plan.json").read_text())
    require({**full, "contests": full["contests"][:100]} == short, "prefix")
    require(len(full["contests"]) == 500 and full["names"] == NAMES, "count/index")
    seeds = set()
    for c in full["contests"]:
        require(c["seed"] not in seeds, "contest seed")
        seeds.add(c["seed"])
        rng = np.random.default_rng(c["seed"])
        ids = iter(rng.permutation(10000)[:240])
        reference = {}
        for level in LEVELS:
            profiles = list(PROFILES)*20
            rng.shuffle(profiles)
            for profile in profiles:
                name = sorted(NAMES)[rng.integers(len(NAMES))]
                seed = int(rng.integers(2**31))
                require(seed not in seeds, "measurement seed")
                seeds.add(seed)
                reference[int(next(ids))] = [level, profile, NAMES.index(name), seed]
        require(len(c["rows"]) == 240 and {i:r for i,*r in c["rows"]} == reference, "draws")
        require(Counter((r[1], r[2]) for r in c["rows"]) ==
                {(l,p):20 for l in LEVELS for p in PROFILES}, "balance")
    return seeds


def forbidden():
    root = Path(os.environ["SCALE"])
    weights = Path(os.environ["WEIGHTS"])
    run = json.loads((weights/"run.json").read_text())
    for f, digest in run["sources"].items():
        require(sha(Path("scripts")/f) == digest, f)
    seen = set()
    validation = hashlib.sha256()
    for group, count in [("C", 516000), ("holdout", 1032)]:
        record = json.loads((weights/f"data-{group}.json").read_text())
        path = root/f"{group}.json"
        require(record["manifest"] == sha(path), group)
        total = hashlib.sha256()
        before = len(seen)
        for block in json.loads(path.read_text())["blocks"]:
            arr = load_array(root, block, "fft")
            total.update(arr)
            if group == "holdout":
                validation.update(arr)
            seen.update(hashes(arr))
        require(len(seen)-before == count and total.hexdigest() == record["inputs"], group)
        print(group, count, total.hexdigest(), flush=True)
    dev = np.stack([spectrum(ch.load_pseudo(i, "dev")) for i in sorted(ch.pseudo_ids("dev"))])
    validation.update(dev)
    require(validation.hexdigest() == run["validation"], "validation")
    seen.update(hashes(dev))
    require(len(seen) == 517092, "dev")
    from cascade_hunters.baseline import Baseline
    baseline = Baseline()
    for seed, repeats in [(412835,20), (280271,5), (153847,15), (705353,40), (20261217,20)]:
        for case in synthetic_cases(baseline, seed=seed, repeats=repeats):
            seen.add(hashlib.sha256(np.ascontiguousarray(spectrum(case.sample))).digest())
        print(seed, len(seen), flush=True)
    np.save(CACHE/"previous.npy", np.array(sorted(seen), dtype="V32"), allow_pickle=False)


def verify(n):
    rows = read("gen", n)
    seeds = check_plan()
    previous = np.load(CACHE/"previous.npy", allow_pickle=False)
    old = {bytes(r) for r in previous}
    fresh = {bytes.fromhex(r[2]) for r in rows}
    require(len(fresh) == n*240 and fresh.isdisjoint(old), "FFT overlap")
    x = np.lib.format.open_memmap(CACHE/f"images{n}.npy", "w+", np.float32, (n*240,188,57))
    for i, h, fft in rows:
        path = CACHE/f"{i}.npz"
        require(sha(path) == h, "measurement")
        with np.load(path, allow_pickle=False) as data:
            x[i] = data["fft"]
            require(hashlib.sha256(x[i]).hexdigest() == fft, "FFT")
    x.flush()
    result = dict(contests=n, seeds500=len(seeds), unique=len(fresh), previous=len(old),
                  overlap=0, images=hashlib.sha256(x).hexdigest(), plan=sha(OUT/"plan500.json"))
    print(result, flush=True)
    freeze(OUT/f"audit{n}.json", result)


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "previous":
        check_plan()
        forbidden()
    else:
        verify(int(sys.argv[1]))
