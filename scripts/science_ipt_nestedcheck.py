"""Reconstruct the nested THF atlas, keeping failed and merged continuations visible."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np

from cascade_science.ipt_reference import Matsubara
from cascade_science.rational_bounds import G, S, integers
from cascade_science.thf_reference import Lattice
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_nested import BETA, LEVELS
from science_ipt_rational import classify
from science_ipt_runs import digest, prepare, json_dump
from science_ipt_weights import write_csv

DIFFS = ["delta_mu", "delta_mf", "delta_g", "delta_sigma", "delta_margin"]
TOL = dict(delta_mf=.01, delta_g=1.e-6, delta_sigma=.01)


def key(row):
    return row["model"], float(row["nu"])


def identity(row):
    return (*key(row), int(row["start"]), int(row["level"]))


def checked_tables(folder, data, hashes):
    raw, proofs = folder/"steps.csv", folder/"witnesses.csv"
    for p in (raw, proofs):
        hashes[str(p)] = digest(p)
    for r, t in zip(read(raw), read(proofs), strict=True):
        i = identity(r)
        if (key(t) != key(r) or i in data or t["series"] != f"nested_{i[3]}_{i[2]}"
                or (int(r["freq"]), int(r["length"])) != LEVELS[i[3]]
                or Q(t["mu_f"]) != Q(float(r["mu_f"])) or int(t["size"]) != 256):
            raise ValueError(f"Mismatched proof at {i}")
        reason, gap = classify(t)
        if (reason != t["reason"] or gap != (int(t["upper_e14"]) if t["upper_e14"] else None)
                or str(bool(reason)) != r["excluded"]):
            raise ArithmeticError(f"Invalid proof at {i}")
        if (max(float(r["ds"]), 40*float(r["dvf"])) > 3.e-7 or float(r["charge_error"]) > 1.e-8
                or float(r["max_imag"]) > 0. or not all(np.isfinite(float(r[k]))
                    for k in ["ds", "dvf", "charge_error", "n0_error", "max_imag", *DIFFS])):
            raise ArithmeticError(f"Invalid numerical check at {i}")
        data[i] = r, t


def compare(model, rows, root, hashes, weighted):
    p, lat, _ = configuration(model, 6, root/"qmc")
    lattice = {6: lat, 12: Lattice.build(p, 12), 24: Lattice.build(p, 24)}
    f = root/"nested"/model/"states.npz"
    hashes[str(f)] = digest(f)
    z = Matsubara(BETA, 512).z[:256]
    with np.load(f) as a:
        vectors = {i: a[str(i)] for i in range(len(LEVELS))}
    seen = defaultdict(set)
    stats, history = [], {}
    for i, (r, proof) in sorted(rows.items()):
        k, level = i[:2], i[3]
        if r["method"] == "weighted":
            s = weighted[r["index"]]
        else:
            pos = int(r["index"])
            if pos in seen[level]:
                raise ValueError("Duplicate matrix index")
            seen[level].add(pos)
            s = vectors[level][pos]
        if (s.shape != (LEVELS[level][0],) or not np.isfinite(s).all()
                or Q(proof["u"]) != Q(float(p.u)) or Q(proof["beta"]) != Q(BETA)):
            raise ValueError("Bad vector or material")
        mf, mc, shift = (float(r[field]) for field in ["mu_f", "mu_c", "shift"])
        vf = k[1]-shift/p.w
        if abs(mc+p.w*vf+p.v*(k[1]-vf)-shift-mf) > 1.e-8:
            raise ArithmeticError("Wrong one-particle shifts")
        g = lattice[LEVELS[level][1]].green(z+mf-7*p.u*vf/8-s[:256], z+mc+1j)[0]
        # vf must be reconstructed from nu-shift/W. Rounding can differ at the last bit.
        rebuilt = integers(g, s[:256])
        if (abs(g[0]-complex(float(r["gf0_re"]), float(r["gf0_im"]))) > 1.e-10
                or any(int(proof[f]) != rebuilt[f] for f in ("size", "sa", "si"))
                or any(abs(int(proof[f])-rebuilt[f])/scale > 1.e-9 for f, scale in
                       [("gi", G), ("ga", G), ("occ", G), ("tr", G*S)])
                or classify(dict(proof, **rebuilt))[0] != proof["reason"]):
            raise ArithmeticError(f"Independent reconstruction failed for {i}")
        if level:
            prev, sg, gg = history[i[:-1]]
            changes = [float(r["mu"])-float(prev["mu"]), mf-float(prev["mu_f"]),
                       max(abs(g-gg)), max(abs(s[:256]-sg[:256])), float(r["margin"])-float(prev["margin"])]
            if max(abs(v-float(r[name])) for v, name in zip(changes, DIFFS, strict=True)) > 1.e-9:
                raise ArithmeticError("Grid shift cannot be reproduced")
        history[i[:-1]] = (r, s, g)
        stats.append((i, r, proof, s))
    if any(seen[i] != set(range(len(arr))) for i, arr in vectors.items()):
        raise ArithmeticError("Unused or out-of-range matrix index")
    return stats


def classify_key(sub):
    levels = defaultdict(list)
    for i, r, proof, s in sub:
        levels[i[3]].append((i[2], r, proof, s))
    n = len(levels[0])
    if not n or sorted(v[0] for v in levels[0]) != list(range(n)):
        raise ValueError("Initial trajectories incomplete")
    rows = []
    for level in range(len(LEVELS)):
        group = levels[level]
        distinct = []
        for j, r, _, s in group:
            if level and j not in [v[0] for v in levels[level-1]]:
                raise ValueError("Missing earlier trajectory")
            mu = float(r["mu"])
            if not any(abs(mu-m) < .001 and max(abs(s-prev)) < .001 for m, prev in distinct):
                distinct.append((mu, s))
        margins = [float(r["margin"]) for _, r, _, _ in group]
        rejected = sum(bool(p["reason"]) for _, _, p, _ in group)
        gaps = [int(p["upper_e14"])*1.e-14 for _, _, p, _ in group if p["upper_e14"]]
        change = {f: max((abs(float(v[f])) for _, v, _, _ in group), default=None) for f in DIFFS}
        row = dict(level=level, starts=n, solved=len(group), distinct=len(distinct), rejected=rejected,
                   any_solution=bool(group), complete=len(group) == n, merged=len(group) > len(distinct),
                   multiple=len(distinct) > 1, any_excluded=rejected > 0, all_excluded=rejected == n,
                   mixed=0 < rejected < len(group), min_margin=min(margins, default=None),
                   max_margin=max(margins, default=None), largest_upper=max(gaps, default=None),
                   last_small=(len(group) == n and level > 0 and all(change[f] <= t for f, t in TOL.items())),
                   **change)
        rows.append(row)
    return rows


def summarize(states, universe, out):
    levels = []
    catalog = []
    for k in sorted(universe):
        group = classify_key(states[k])
        order = dict(model=k[0], nu=k[1])
        levels.extend(dict(**order, **r) for r in group)
        last = group[-1]
        catalog.append(dict(**order, starts=last["starts"], solved=last["solved"], distinct=last["distinct"],
                            complete=last["complete"], all_excluded=last["all_excluded"],
                            all_grids=all(r["all_excluded"] for r in group),
                            some_grid=any(r["any_excluded"] for r in group),
                            inconsistent=any(r["mixed"] for r in group),
                            last_small=last["last_small"], upper=last["largest_upper"],
                            **{name: last[name] for name in DIFFS}))
    write_csv(out/"levels.csv", levels)
    write_csv(out/"catalog.csv", catalog)
    by_grid, changes = [], []
    for level, (size, length) in enumerate(LEVELS):
        group = [r for r in levels if r["level"] == level]
        all_rows = [r for subs in states.values() for i, r, _, _ in subs if i[3] == level]
        results = {name: sum(r[name] for r in group) for name in
                   ("solved", "distinct", "rejected", "any_solution", "complete", "merged", "multiple",
                    "any_excluded", "all_excluded", "mixed", "last_small")}
        residuals = {"max_"+f: max(abs(float(r[f])) for r in all_rows)
                     for f in ["ds", "dvf", "charge_error", "n0_error"]}
        by_grid.append(dict(level=level, size=size, length=length, **results, **residuals))
        if level:
            for f in DIFFS:
                for subset, section in [("all", group), ("complete", [r for r in group if r["complete"]]),
                                        ("single", [r for r in group if r["starts"] == 1])]:
                    pairs = [(r[f], r["model"], r["nu"]) for r in section if r[f] is not None]
                    worst, model, nu = max(pairs)
                    q = np.quantile([x for x, _, _ in pairs], [.5, .9, .99])
                    changes.append(dict(level=level, metric=f, subset=subset, keys=len(pairs), median=q[0],
                                        q90=q[1], q99=q[2], maximum=worst, model=model, nu=nu))
    write_csv(out/"by_grid.csv", by_grid)
    write_csv(out/"changes.csv", changes)
    totals = {name: sum(r[name] for r in catalog) for name in
              ("starts", "complete", "all_excluded", "all_grids", "some_grid", "inconsistent", "last_small")}
    totals.update(keys=len(universe), stable_excluded=sum(r["all_grids"] and r["last_small"] for r in catalog),
                  persistent_models=len({r["model"] for r in catalog if r["all_grids"]}),
                  stable_models=len({r["model"] for r in catalog if r["all_grids"] and r["last_small"]}))
    json_dump(out/"summary.json", totals)
    print(totals, flush=True)
    for variable in ("model", "nu"):
        entries = []
        for x in sorted({r[variable] for r in catalog}):
            subset = [r for r in catalog if r[variable] == x]
            entries.append({variable: x, "total": len(subset),
                            **{k: sum(r[k] for r in subset) for k in
                               ("complete", "all_excluded", "all_grids", "some_grid", "last_small")}})
        write_csv(out/(variable+".csv"), entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--bridge", type=Path)
    a = parser.parse_args()
    root, hashes = a.root, {}
    source = root/"weights/weights.csv"
    hashes[str(source)] = digest(source)
    universe = {key(r) for r in read(source)}
    if len(universe) != 3444 or len({k[0] for k in universe}) != 86:
        raise ValueError("Expected the released atlas")
    meta = json.loads((root/"nested/run.json").read_text())["settings"]
    for f, code in meta["hashes"].items():
        if digest(Path(f)) != code:
            raise ValueError("Upstream data changed")
    table, weighted = {}, {}
    checked_tables(root/"nested", table, hashes)
    file = root/"nested/failures.json"
    hashes[str(file)] = digest(file)
    failed = {identity(r) for r in json.loads(file.read_text())}
    source_keys = {i[:2] for i in table if i[-1] == 0}
    if source_keys != universe:
        raise ValueError("Coverage of the recovered roots changed")
    primary = set(table)
    expected = {(*k[:3], j) for k in table if k[-1] == 0 for j in range(4)}
    missing = expected-primary
    if missing != {(*i[:3], j) for i in failed for j in range(i[3], 4)}:
        raise ValueError("Unrecorded failure")
    if a.bridge:
        track = a.bridge/"history.json"
        hashes[str(track)] = digest(track)
        if (a.bridge/"steps.csv").exists():
            checked_tables(a.bridge, table, hashes)
            file = a.bridge/"states.npz"
            hashes[str(file)] = digest(file)
            with np.load(file) as z:
                weighted = {k: z[k] for k in z.files}
            if (table.keys()-primary) - missing:
                raise ValueError("Unexpected additional state")
    states = defaultdict(list)
    models = sorted({k[0] for k in universe})
    for model in models:
        rows = compare(model, {i: pair for i, pair in table.items() if i[0] == model}, root, hashes, weighted)
        for i, r, proof, s in rows:
            states[i[:2]].append((i, r, proof, s))
        print(model, len(rows), Counter(p["reason"] or "open" for _, _, p, _ in rows), flush=True)
    prepare(a.out, inputs=hashes, tolerances=TOL, merge=.001, initial_failures=len(failed),
            replaced=len(table)-len(primary), levels=LEVELS, seed=None)
    summarize(states, universe, a.out)


if __name__ == "__main__":
    main()
