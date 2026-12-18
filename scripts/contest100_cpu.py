"""Генерация и независимое распознавание. Запуск из пустой копии на Sage."""
import hashlib
import json
import os
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cascade_hunters as ch
import numpy as np
from cascade_hunters._pseudo_set import LEVELS, PROFILES, params_for
from cascade_hunters._pseudoexp import Grid, make_pseudo
from cnn_bench import spectrum
from cnn_scale_data import require, sha

OUT = Path("outputs/contest100")
CACHE = Path("cache")
ROOT = 0xF90AB825C379DA4B7743CA6529C843FA
RULE = ("C 161280, seeds 17/43/91. BCE nearest grid in grid steps, CE argmax. "
        "Six votes, ties by mean CE softmax then first grid index. Hybrid: probe unless "
        "gap < 0.001 and ensemble plus all CE select probe runner-up.")
KEYS = ("bias", "gate", "didv", "current")
NAMES = [r["name"] for r in ch.theory_index()]


def freeze(path, data):
    body = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False)
    if path.exists():
        require(path.read_text() == body, str(path))
    else:
        with path.open("x") as f:
            f.write(body)
    return sha(path)


def plan(count=100):
    require(len(set(NAMES)) == len(NAMES) == 86, "theory")
    old = {412835: 240, 280271: 60, 153847: 180, 705353: 480, 20261217: 240}
    used = set(old) | {80331, 17, 43, 91, 61027, 2026}
    for s, n in old.items():
        rng = np.random.default_rng(s)
        for _ in range(n):
            rng.integers(86)
            used.add(int(rng.integers(2**31)))
    master = np.random.default_rng(ROOT)
    contests = []
    while len(contests) < count:
        seed = int.from_bytes(master.bytes(16), "big")
        rng = np.random.default_rng(seed)
        ids = rng.permutation(10000)[:240].tolist()
        rows = []
        for level in LEVELS:
            profiles = list(PROFILES) * 20
            rng.shuffle(profiles)
            for profile in profiles:
                name = sorted(NAMES)[rng.integers(86)]
                draw = int(rng.integers(2**31))
                rows.append([ids[len(rows)], level, profile, NAMES.index(name), draw])
        seeds = {r[-1] for r in rows}
        if len(seeds) == 240 and used.isdisjoint(seeds | {seed}):
            used.update(seeds | {seed})
            rng.shuffle(rows)
            contests.append(dict(seed=seed, rows=rows))
    return dict(root=ROOT, rule=RULE, names=NAMES, contests=contests)


@lru_cache(maxsize=86)
def theory(i):
    return ch.load_theory(NAMES[i])


def generate(task):
    idx, (_, level, profile, group, seed) = task
    rng = np.random.default_rng(seed)
    p = params_for(PROFILES[profile], LEVELS[level], rng, jitter=(.7, 1.3))
    pe = make_pseudo(theory(group), p, Grid.like("wong2020-low"), rng, max_nu_gap=.151)
    sample = {k: pe[k].astype(np.float32) for k in KEYS}
    fft = np.ascontiguousarray(spectrum(sample))
    path = CACHE / f"{idx}.npz"
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, **sample, fft=fft)
    path.with_suffix(".tmp").replace(path)
    return idx, sha(path), hashlib.sha256(fft).hexdigest(), os.getpid()


def init():
    global matcher
    from cascade_matcher.matcher import Matcher
    matcher = Matcher()


def probe(task):
    idx, digest, _ = task
    path = CACHE / f"{idx}.npz"
    require(sha(path) == digest, "measurement hash")
    with np.load(path, allow_pickle=False) as data:
        measured = {k: data[k].astype(float) for k in ("gate", "didv", "bias")}
    a, b = matcher.rank(measured, method="probe", limit=2)
    return idx, NAMES.index(a.name), NAMES.index(b.name), a.score, b.score, os.getpid()


def timed(pool, fn, tasks):
    t = perf_counter()
    rows = list(pool.map(fn, tasks)) if pool else list(map(fn, tasks))
    elapsed = perf_counter()-t
    require([r[0] for r in rows] == [r[0] for r in tasks], "order")
    return [r[:-1] for r in rows], elapsed, len({r[-1] for r in rows})


def execute(mode, jobs, workers, start=0):
    fn = generate if mode == "gen" else probe
    started = perf_counter()
    with ProcessPoolExecutor(workers, initializer=None if fn == generate else init) as pool:
        for c in range(start, len(jobs)//240):
            target = OUT / f"{mode}{c:03}.json"
            batch = jobs[c*240:(c+1)*240]
            if target.exists():
                rows = json.loads(target.read_text())
                require([r[0] for r in rows] == [r[0] for r in batch], "resume")
                if fn == generate:
                    require(all(sha(CACHE / f"{i}.npz") == h for i,h,_ in rows), "cache")
                continue
            rows, elapsed, pids = timed(pool, fn, batch)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, allow_nan=False))
            tmp.replace(target)
            print(mode, c+1, round(elapsed, 3), pids, "load", os.getloadavg()[0],
                  Path("/proc/meminfo").read_text().splitlines()[2], flush=True)
    print(mode, "total", perf_counter()-started, "max_child_KiB",
          resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, flush=True)


def read(mode, count=100, *, original=False):
    directory = OUT
    if mode == "probe" and not original and (OUT/"sage").is_dir():
        directory = OUT/"sage"
    rows = [r for c in range(count) for r in json.loads((directory/f"{mode}{c:03}.json").read_text())]
    require([r[0] for r in rows] == list(range(count*240)), "coverage")
    return rows


def main():
    if sys.argv[1:] not in ([], ["freeze"], ["extend"]):
        raise SystemExit("freeze | extend | no argument for first 100")
    count = 500 if sys.argv[1:] else 100
    data = plan(count)
    first = {**data, "contests": data["contests"][:100]}
    print("plan", freeze(OUT/"plan.json", first), RULE, flush=True)
    if count == 500:
        print("extended", freeze(OUT/"plan500.json", data), flush=True)
        if sys.argv[1] == "freeze":
            return
        read("probe")
    tasks = list(enumerate(r for c in data["contests"] for r in c["rows"]))
    start = 0 if count == 100 else 100
    execute("gen", tasks, 16, start)
    measurements = read("gen", count)
    for j in (1, 2):
        require(len({r[j] for r in measurements}) == count*240, "duplicates")
    execute("probe", measurements, 16, start)
    read("probe", count)


if __name__ == "__main__":
    main()
