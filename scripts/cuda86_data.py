"""Generate original and paired common-support inputs using the pinned measurement model."""
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import cascade_hunters as ch
from cascade_hunters._pseudo_set import LEVELS, PROFILES, params_for
from cascade_hunters._pseudoexp import Grid, TheoryCascade, make_pseudo
from cascade_hunters.io import mirrored
from scripts.cnn_bench import KEYS, spectrum


def table(path, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def energy(key, a, b):
    x = a.astype(float)
    return {key+"_ref2": float(np.sum(x*x)), key+"_err2": float(np.sum((b.astype(float)-x)**2))}


def relative(rows, key):
    return (sum(r[key+"_err2"] for r in rows)/sum(r[key+"_ref2"] for r in rows))**.5


def compatible(nu):
    return len(nu) > 1 and nu[0] == 0 and np.diff(nu).max() <= .302


def measure(cascade, params, state):
    # Each call starts immediately after the same parameter draw.
    rng = np.random.default_rng(0)
    rng.bit_generator.state = state
    pe = make_pseudo(cascade, params, Grid.like(), rng, max_nu_gap=.151)
    fft = spectrum(pe)
    didv = pe["didv"][:, abs(pe["gate"]) <= 28].astype(np.float32)
    audit = {k: v for k, v in pe["truth"].items() if k != "source"}
    audit["rng_end"] = rng.bit_generator.state
    return fft, didv, audit


def generate(task):
    out, i, name = task
    base = out / "maps" / name
    stats = json.loads(Path(str(base)+".json").read_text())
    points = stats["points"]
    valid = [p for p in points if p["ok"]]
    ref = ch.load_theory(name, mirror=False)
    original = mirrored(ref)
    with np.load(str(base)+".npz") as data:
        nu = data["targets"]
        np.testing.assert_array_equal(data["w"], ref.w)
        np.testing.assert_array_equal(nu, [p["target"] for p in valid])
        take = np.isin(ref.nu, nu)
        np.testing.assert_array_equal(ref.nu[take], nu)
        gpu = mirrored(TheoryCascade(data["w"], nu, data["A_f"], data["A_c"], {"name": name}))
    full = bool(take.all())
    paired = compatible(nu)
    reduced = original if full else mirrored(TheoryCascade(ref.w, nu, ref.Af[take], ref.Ac[take], {}))
    np.testing.assert_array_equal(reduced.nu, gpu.nu)
    missing = [p["target"] for p in points if not p["ok"]]
    absent = sorted(set((np.arange(41)/10).tolist()) - set(ref.nu))
    info = dict(group=i, name=name, n=len(points), valid=len(valid), full=full, paired=paired,
                absent=absent, failed=missing, bad=sum(max(p["A_f"], p["A_c"]) > .05 for p in valid),
                af=relative(valid, "A_f"), ac=relative(valid, "A_c"))
    info["passed"] = full and not info["bad"] and max(info["af"], info["ac"]) <= .01
    records = []
    images = {"original": [], "reduced": [], "gpu": []}
    for rep in range(5):
        for j, (level, scale) in enumerate(LEVELS.items()):
            for k, (profile, families) in enumerate(PROFILES.items()):
                rng = np.random.default_rng([80331, i, rep, j, k])
                params = params_for(families, scale, rng, jitter=(.7, 1.3))
                state = rng.bit_generator.state
                a = measure(original, params, state)
                images["original"].append(a[0])
                record = dict(group=i, id=f"{name}/{rep}/{level}/{profile}", rep=rep,
                              level=level, profile=profile, params=json.dumps(params, sort_keys=True))
                if paired:
                    left = a if full else measure(reduced, params, state)
                    right = measure(gpu, params, state)
                    if left[2] != right[2]:
                        raise ValueError("Inconsistent measurement or RNG")
                    images["reduced"].append(left[0])
                    images["gpu"].append(right[0])
                    record.update(**energy("fft", left[0], right[0]), **energy("didv", left[1], right[1]),
                                  audit=hashlib.sha256(json.dumps(left[2], sort_keys=True).encode()).hexdigest())
                records.append(record)
    if paired:
        info.update(didv=relative(records, "didv"), fft=relative(records, "fft"))
    np.savez(out / "images" / f"{i}.npz", **{k: np.stack(v) for k, v in images.items() if v})
    return info, records, [dict(group=i, **p) for p in points]


def main(out):
    start = perf_counter()
    (out / "images").mkdir()
    index = ch.theory_index()
    names = [r["name"] for r in index]
    labels = np.array([[r[k] for k in KEYS] for r in index])
    assert len(set(map(tuple, labels))) == len(names) == 86
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(generate, [(out, i, name) for i, name in enumerate(names)]))
    maps, records, points = zip(*results)
    points = sum(points, [])
    records = sum(records, [])
    table(out / "maps.csv", maps)
    table(out / "measurements.csv", records)
    table(out / "nodes.csv", points)
    answers = ch.dev_answers()
    assert len(answers) == 60 and set(answers) == set(ch.pseudo_ids())
    dev, samples = [], []
    for uid, row in sorted(answers.items()):
        i = names.index(row["cascade"])
        np.testing.assert_allclose(labels[i], [row[k] for k in KEYS])
        dev.append(spectrum(ch.load_pseudo(uid)))
        samples.append(dict(id=uid, level=row["level"], group=i, profile=row["profile"]))
    np.save(out / "dev.npy", np.stack(dev))
    np.save(out / "labels.npy", labels)
    table(out / "dev.csv", samples)
    summary = dict(seconds=perf_counter()-start, passed=sum(m["passed"] for m in maps),
                   converged=sum(p.get("converged", False) for p in points),
                   fills=sum(p.get("attempt")==-1 for p in points))
    for key in ("full", "paired", "all"):
        groups = [m["group"] for m in maps if key == "all" or m[key]]
        nodes = [p for p in points if p["group"] in groups and p["ok"]]
        metrics = dict(maps=len(groups), nodes=len(nodes), af=relative(nodes, "A_f"),
                       ac=relative(nodes, "A_c"), bad=sum(max(p["A_f"], p["A_c"]) > .05 for p in nodes))
        if key != "all":
            for split in ("train", "new", "both"):
                subset = [r for r in records if r["group"] in groups and
                          (split == "both" or (r["rep"] == 4) == (split == "new"))]
                metrics[split] = dict(n=len(subset), fft=relative(subset, "fft"), didv=relative(subset, "didv"))
        summary[key] = metrics
    print(summary)
    (out / "generation.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
