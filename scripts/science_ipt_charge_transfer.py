"""Bound charge transfer even allowing mixtures of identified IPT roots. Test an ideal inverse probe."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np

from science_ipt_ctcheck import read
from science_ipt_runs import digest, prepare, json_dump
from science_ipt_third_axis import MODELS
from science_ipt_weights import write_csv

WINDOW = [27, 28, 29, 30, 31]
TEMP = 11.6
KEYS = ("mu_c", "nf", "midpoint")
SCALE = np.array([.5, .003, .003])
CENTERS = [("third_ct", "low"), ("third_ct", "high"), ("third_deep", "low"), ("third_deep", "high")]


def tick(x):
    if abs(10*float(x)-round(10*float(x))) > 1.e-7:
        raise ValueError("Nonuniform filling")
    return round(10*float(x))


def collect(root, files):
    def records(path):
        files[str(path)] = digest(path)
        return read(path)
    q = root/"third_results"
    inputs = json.loads((q/"digest.json").read_text())
    files[str(q/"digest.json")] = digest(q/"digest.json")
    if any(Path(k).name != k or digest(q/k) != v for k, v in inputs.items()):
        raise ValueError("CT observations changed")
    proj = defaultdict(list)
    for r in records(q/"projections.csv"):
        proj[r["batch"], r["series"], tick(r["nu"])].append(r)
    states = defaultdict(dict)
    for r in records(q/"states.csv"):
        code, j = r["code"], tick(r["nu"])
        s = (r["series"], r["start"])
        trials = proj[s[0], code+"_"+s[1], j]
        if (r["verified"] != "True" or len(trials) != 3 or s in states[code, j]
                or r["axis"] != str(int(s[0] == "third_deep"))):
            raise ValueError("Inconsistent CT sample")
        r["proj_error"] = max(abs(float(v["dn_lattice"])) for v in trials)
        states[code, j][s] = r
    for code, j in product(MODELS, WINDOW):
        if set(states[code, j]) != set(CENTERS if j == 29 else CENTERS[:1]):
            raise ValueError("Incomplete CT sample")
    models = {r["name"]: r for r in records(root/"instruments/models.csv")}
    roots = defaultdict(list)
    for name in models:
        for r in records(root/"nested"/name/"steps.csv"):
            j = tick(r["nu"])
            if not 26 <= j <= 32:
                continue
            a = int(r["level"])
            if (r["model"] != name or (int(r["length"]), int(r["freq"])) !=
                    [(6, 512), (6, 1024), (12, 1024), (24, 1024)][a] or
                    max(float(r["ds"]), 40*float(r["dvf"])) > 3.e-7 or float(r["charge_error"]) > 1.e-8):
                raise ValueError("Incorrect IPT mesh or residual")
            roots[f"axis{a}", name, j].append(r)
    for r in records(root/"resolution_full02/states.csv"):
        j = tick(r["nu"])
        if 26 <= j <= 32 and r["verified"] == "True":
            roots[r["level"], r["model"], j].append(r)
    if len(models) != 86:
        raise ValueError("Incomplete parameter grid")
    return states, roots, models


def interval(rows, extra=.003):
    lo, hi = [], []
    for r in rows:
        radius = extra+3*float(r["se_nf"])+r["proj_error"]
        lo.append(float(r["nf"])-radius)
        hi.append(float(r["nf"])+radius)
    return min(lo), max(hi)


def spans(roots, states):
    levels = sorted({k[0] for k in roots})
    for code, name in MODELS.items():
        for level in levels:
            for j in WINDOW[:-1]:
                a, b = roots.get((level, name, j)), roots.get((level, name, j+1))
                if not a or not b:
                    continue
                c, d = states[code, j], states[code, j+1]
                for error in (0., .003):
                    ca, cb = interval(c.values(), error)
                    da, db = interval(d.values(), error)
                    x = np.array([float(r["nf"]) for r in a])
                    y = np.array([float(r["nf"]) for r in b])
                    ds = 8*(y[None, :]-x[:, None])
                    raw, conservative = [], []
                    for u, v in product(c.values(), d.values()):
                        margin = 3*np.hypot(float(u["se_nf"]), float(v["se_nf"]))
                        value = float(v["nf"])-float(u["nf"])
                        raw.append(8*value)
                        conservative.append(8*(value-margin))
                    yield dict(code=code, level=level, nu=j/10, error=error, na=len(a), nb=len(b),
                               n_ct_lo=ca, n_ct_hi=cb, n_ipt_lo=x.min(), n_ipt_hi=x.max(),
                               n_gap=max(0., x.min()-cb, ca-x.max()), raw_lo=min(raw), raw_hi=max(raw),
                               stats_lo=min(conservative), ct_lo=8*(da-cb), ct_hi=8*(db-ca),
                               ipt_lo=ds.min(), ipt_hi=ds.max(),
                               gap=max(0., 8*(da-cb)-ds.max(), ds.min()-8*(db-ca)),
                               pair_a=sum(float(r["margin"]) >= -1.e-5 for r in a),
                               pair_b=sum(float(r["margin"]) >= -1.e-5 for r in b))


def point(row):
    return [float(row[k]) for k in KEYS]


def library(roots, names, level, mode, shift):
    result = {}
    for name in names:
        entries = []
        for i in WINDOW:
            candidates = roots.get((level, name, i+shift), [])
            if mode == "first":
                candidates = [r for r in candidates if r.get("start", "0") == "0"]
            if mode == "pairs":
                candidates = [r for r in candidates if float(r["margin"]) >= -1.e-5]
            if not candidates:
                break
            entries.append([point(r) for r in candidates])
        if len(entries) == len(WINDOW):
            result[name] = np.array(list(product(*entries)))
    return result


def distances(rows, observation, use):
    diff = (rows[:, use]-observation[use])/SCALE
    ms = np.mean(diff**2, axis=1)
    z = np.asarray(WINDOW)[use].astype(float)
    z -= z.mean()
    fluct = diff[:, :, 0]
    resid = fluct-fluct.mean(axis=1)[:, None]-(fluct@z)[:, None]*z/(z@z)
    sq = np.mean(resid**2, axis=1)
    return np.sqrt(np.column_stack([ms, ms.mean(axis=1), sq, (sq+ms[:, 1]+ms[:, 2])/3]))


def ranks(names, states, roots):
    keys = [*KEYS, "full", "curvature", "partial"]
    for level, mode in [("axis1", "all"), ("axis1", "first"), ("axis1", "pairs"),
                        ("axis0", "all"), ("axis2", "all"), ("axis3", "all"),
                        ("cpu", "all"), ("fp64", "all"), ("eighth", "all")]:
        maps, source, dx = [], [], []
        for shift in [0, -1, 1]:
            for name, group in library(roots, names, level, mode, shift).items():
                maps.extend(group)
                source.extend([name]*len(group))
                dx.extend([shift]*len(group))
        if not maps:
            continue
        bank, shift = np.stack(maps), np.asarray(dx)
        which = {q: i for i, q in enumerate(names)}
        location = np.array([which[n] for n in source])
        for code, true in MODELS.items():
            for center in CENTERS:
                values = np.array([point(states[code, i][center if i == 29 else CENTERS[0]]) for i in WINDOW])
                for leave in ([None]+WINDOW if center == CENTERS[0] else [None]):
                    use = np.asarray(WINDOW) != (-1 if leave is None else leave)
                    score = distances(bank, values, use)
                    for moved in ([False, True] if leave is None else [False]):
                        mask = np.ones(len(bank), bool) if moved else shift == 0
                        best = np.full((len(names), len(keys)), np.inf)
                        np.minimum.at(best, location[mask], score[mask])
                        for k, metric in enumerate(keys):
                            s = best[:, k]
                            if not np.isfinite(s).any():
                                continue
                            low, actual = s.min(), s[which[true]]
                            winner = list(names)[int(s.argmin())]
                            pick = int(np.flatnonzero(mask & (location == which[winner]) & (score[:, k] == low))[0])
                            yield dict(level=level, mode=mode, code=code, true=true, center="_".join(center),
                                       leave=None if leave is None else leave/10, offset=moved, metric=metric,
                                       available=int(np.isfinite(s).sum()), truth_present=bool(np.isfinite(actual)),
                                       winner=winner, shift=shift[pick]/10, best=low,
                                       actual=actual if np.isfinite(actual) else None,
                                       ties=int(np.sum(s <= low+1.e-9)), within=int(np.sum(s <= 1.)),
                                       rank=1+int(np.sum(s < actual-1.e-9)) if np.isfinite(actual) else None,
                                       **{k: names[winner][k] for k in ("theta", "eps", "w0w1")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    a = parser.parse_args()
    files = {}
    states, roots, models = collect(a.root, files)
    prepare(a.out, inputs=files, keys=KEYS, scales=SCALE.tolist(), temperature=TEMP, seed=None,
            centers=CENTERS, range=WINDOW)
    write_csv(a.out/"spans.csv", list(spans(roots, states)))
    write_csv(a.out/"ranks.csv", list(ranks(models, states, roots)))
    json_dump(a.out/"digest.json", {p.name: digest(p) for p in sorted(a.out.iterdir())})


if __name__ == "__main__":
    main()
