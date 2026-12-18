"""Replay every continuous-zone fixed point, its exact witness and frequency drift."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np

from cascade_science.radial import Hexagon
from cascade_science.thf_reference import State
from science_ipt_axis import configuration
from science_ipt_continuum import problem
from science_ipt_ctcheck import read
from science_ipt_nested import BETA, evaluate
from science_ipt_nestedcheck import DIFFS, TOL, key
from science_ipt_radial import change, green
from science_ipt_rational import classify
from science_ipt_runs import digest, prepare, json_dump
from science_ipt_weights import write_csv


def identity(r):
    return (*key(r), int(r["start"]), int(r.get("trial", -1)))


def sources(folder, name):
    tables = read(folder/"steps.csv"), read(folder/"witnesses.csv")
    out = []
    for r, t in zip(*tables, strict=True):
        if key(r) != key(t):
            raise ValueError("Proof row mismatch")
        if r["model"] == name:
            out.append((r, t))
    return out


def recheck(q, s, r, t):
    model, nu, j, trial = identity(r)
    n = int(r["size"])
    expected = f"continuous_{n}_{j}" if trial < 0 else f"retry_{n}_{j}_{trial}"
    reason, gap = classify(t)
    if (t["series"] != expected or reason != t["reason"] or str(bool(reason)) != r["excluded"]
            or gap != (int(t["upper_e14"]) if t["upper_e14"] else None)
            or n != q.grid.size or Q(t["u"]) != Q(float(q.model.u)) or Q(t["beta"]) != Q(BETA)
            or Q(t["mu_f"]) != Q(float(r["mu_f"])) or s.shape != (n,) or not np.isfinite(s).all()):
        raise ValueError(f"Invalid proof in {model}, {nu}, {j}, {trial}, {n}")
    state = State(float(r["vf"]), float(r["seed_mu"]), float(r["seed_mt"]), s)
    row, witness, g = evaluate(q, nu, state)
    if any(float(r[k]) != v for k, v in row.items()):
        raise ArithmeticError(f"Failed fixed point replay at {identity(r)}, {n}")
    if any(t[k] != ("" if v is None else str(v)) for k, v in witness.items()):
        raise ArithmeticError(f"Failed witness replay at {identity(r)}, {n}")
    return row, g


def verify(job):
    root, name, orders, sizes, retry = job
    p = configuration(name, 6, root/"qmc")[0]
    src = root/"continuum"/name
    raw = root/"radial"/name
    initial = {(float(r["nu"]), int(r["start"])): r for r in read(raw/"steps.csv")
               if int(r["order"]) == orders[0]}
    reduced = problem(p, Hexagon(p, orders[0]), 1024, False)
    test = Hexagon(p, orders[1], False)
    grids = {n: problem(p, test, n, True) for n in sizes}
    with np.load(raw/"states.npz", allow_pickle=False) as z:
        start = z[str(orders[0])]
    with np.load(src/"states.npz", allow_pickle=False) as z:
        data = {n: z[str(n)] for n in sizes}
    records = sources(src, name)
    backup = {}
    if retry:
        folder = root/"continuum_retry"
        extra = sources(folder, name)
        records.extend(extra)
        with np.load(folder/"states.npz", allow_pickle=False) as z:
            backup = {r["index"]: z[r["index"]] for r, _ in extra}
    seen = defaultdict(set)
    hist, proof, groups = {}, {}, defaultdict(list)
    for r, t in records:
        i, n = identity(r), int(r["size"])
        if (i, n) in proof:
            raise ValueError("Duplicate outcome")
        if i[-1] < 0:
            idx = int(r["index"])
            seen[n].add(idx)
            s = data[n][idx]
        else:
            s = backup[r["index"]]
        row, g = recheck(grids[n], s, r, t)
        if n == sizes[0] and i[-1] < 0:
            init = initial[i[1:3]]
            v = start[int(init["index"])]
            hist[i] = init, v, green(reduced, i[1], init, v)
        if i in hist:
            drift = change(row, s, g, *hist[i])
            if any(abs(float(r[k])-v) > 1.e-12 for k, v in drift.items()):
                raise ArithmeticError("Changed drift")
        elif n != sizes[0]:
            raise ValueError("No initial state")
        hist[i] = row, s, g
        proof[i, n] = t
        if n == sizes[-1]:
            groups[i[:2]].append((i, r, s))
    if (any(seen[n] != set(range(len(data[n]))) for n in sizes)
            or {i[1:3] for i in hist if i[-1] < 0} != initial.keys()
            or len(proof) != len(hist)*len(sizes)):
        raise ValueError("Incomplete continuation")
    stats = []
    for (_, nu), group in sorted(groups.items()):
        distinct = []
        for i, r, s in group:
            if not any(abs(float(r["mu"])-m) < .001 and np.max(abs(s-v)) < .001 for m, v in distinct):
                distinct.append((float(r["mu"]), s))
        gaps = [int(proof[i, sizes[-1]]["upper_e14"])*1.e-14 for i, _, _ in group
                if proof[i, sizes[-1]]["upper_e14"]]
        bad = sum(bool(proof[i, sizes[-1]]["reason"]) for i, _, _ in group)
        movement = {f: max(abs(float(r[f])) for _, r, _ in group) for f in DIFFS}
        stats.append(dict(model=name, nu=nu, direct=sum(i[-1] < 0 for i, _, _ in group),
                          extra=sum(i[-1] >= 0 for i, _, _ in group), distinct=len(distinct),
                          tested=len(group), rejected=bad, any_excluded=bad > 0, mixed=0 < bad < len(group),
                          all_excluded=bad == len(group), both=all(proof[i, n]["reason"]
                              for i, _, _ in group for n in sizes),
                          last_small=all(movement[k] <= v for k, v in TOL.items()),
                          largest_upper=max(gaps, default=None), **movement))
    return stats


def summarize(catalog, out, root, extra):
    ref = {key(r): r for r in read(root/"nested_with_bridge/catalog.csv")}
    agg, totals = [], {}
    for k, v in sorted(ref.items()):
        row = catalog.get(k)
        if row is None:
            continue
        direct = int(v["starts"]) == row["direct"]
        row.update(starts=int(v["starts"]), complete=direct, nested=v["all_grids"] == "True",
                   combined=direct and v["all_grids"] == "True" and row["both"] and row["last_small"])
        agg.append(row)
    if len(catalog) != len(agg):
        raise ValueError("Unexpected keys")
    totals.update(keys=len(ref), solved=len(agg), models=len({r["model"] for r in agg}),
                  merged=sum(r["tested"] > r["distinct"] for r in agg),
                  multiple=sum(r["distinct"] > 1 for r in agg),
                  rejected_models=len({r["model"] for r in agg if r["all_excluded"]}),
                  combined_models=len({r["model"] for r in agg if r["combined"]}))
    for k in ("direct", "extra", "distinct", "tested", "rejected", "any_excluded", "mixed",
              "all_excluded", "both", "last_small", "complete", "combined"):
        totals[k] = sum(r[k] for r in agg)
    write_csv(out/"catalog.csv", agg)
    table = read(root/"continuum/steps.csv")
    if extra:
        table.extend(read(root/"continuum_retry/steps.csv"))
    transforms = read(root/"continuum/transform.csv")
    if ({identity(r) for r in transforms} != {identity(r) for r in table if "trial" not in r}
            or len(transforms) != totals["direct"]):
        raise ValueError("Transform audit coverage mismatch")
    metrics = []
    for n in sorted({int(r["size"]) for r in table}):
        base = [r for r in table if int(r["size"]) == n]
        for tag, sample in (("all", base), ("direct", [r for r in base if "trial" not in r])):
            for k in DIFFS+["radial_g", "radial_margin", "radial_mu", "ds", "dvf", "charge_error", "n0_error"]:
                values = [(abs(float(r[k])), *identity(r)) for r in sample if r[k]]
                high, model, nu, j, trial = max(values)
                q = np.quantile([x[0] for x in values], [.5, .9, .99])
                metrics.append(dict(size=n, group=tag, metric=k, count=len(values), median=q[0],
                                    q90=q[1], q99=q[2], maximum=high, model=model, nu=nu, start=j, trial=trial))
    write_csv(out/"changes.csv", metrics)
    for field in ("old", "old_full", "new", "new_full", "old_change", "new_change",
                  "at_same_order", "full_order"):
        x = np.array([float(r[field]) for r in transforms])
        totals[field] = {"max": float(x.max()), "median": float(np.median(x)),
                         "above_3e-7": int((x > 3.e-7).sum())}
    totals["initial_failures"] = sum(r["initial_ok"] != "True" for r in transforms)
    json_dump(out/"summary.json", totals)
    print(totals, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--retry", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    src = a.root/"continuum"
    cfg = json.loads((src/"run.json").read_text())["settings"]
    if cfg["beta"] != BETA or cfg["only_failed"] or json.loads((src/"failures.json").read_text()):
        raise ValueError("Need complete continuation")
    paths = [src/k for k in ("run.json", "failures.json", "steps.csv", "witnesses.csv", "transform.csv")]
    paths.append(a.root/"nested_with_bridge/catalog.csv")
    if a.retry:
        paths.extend(a.root/"continuum_retry"/k for k in ("run.json", "steps.csv", "witnesses.csv", "states.npz"))
    jobs, catalog = [], {}
    for name in cfg["models"]:
        paths.extend(src/name/k for k in ("steps.csv", "witnesses.csv", "states.npz"))
        for f in ("steps.csv", "states.npz"):
            file = a.root/"radial"/name/f
            if cfg["inputs"][str(file)] != digest(file):
                raise ValueError("Input trajectory changed")
        jobs.append((a.root, name, cfg["orders"], cfg["sizes"], a.retry))
    for k in ("steps.csv", "witnesses.csv", "transform.csv"):
        if read(src/k) != [r for name in cfg["models"] for r in read(src/name/k)]:
            raise ValueError("Concatenation changed")
    prepare(a.out, inputs={str(p): digest(p) for p in paths}, retry=a.retry, rng=None, workers=a.workers)
    with ProcessPoolExecutor(a.workers) as pool:
        for job, entries in zip(jobs, pool.map(verify, jobs), strict=True):
            catalog.update({key(r): r for r in entries})
            print(job[1], len(entries), flush=True)
    summarize(catalog, a.out, a.root, a.retry)


if __name__ == "__main__":
    main()
