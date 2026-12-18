"""Test candidate branch assignments and compare explicit search with an independent row scan."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from science_ipt_qmc_data import checked, finish, record
from science_ipt_runs import digest
from science_ipt_weights import write_csv

COORDINATES = ("mu_c", "nf", "midpoint")
LIMIT = np.array([.5, .003, .003])
SCALES = (.5, 1., 2.)


def read(path, inputs):
    inputs[str(path)] = digest(path)
    with path.open() as f:
        yield from csv.DictReader(f)


def state(r):
    return np.array([r[k] for k in COORDINATES], float)


def match(a, b, candidates, scale):
    """Conservative assignment to disjoint boxes. No nearest if out of range."""
    hits = []
    for q in (a, b):
        d = np.max(abs(candidates-q)/LIMIT, axis=-1)
        i = np.flatnonzero(d <= scale)
        hits.append(int(i[0]) if len(i) == 1 else -1)
    i, j = hits
    if i < 0 or j < 0:
        status = "none" if i == j else "left" if i >= 0 else "right"
    elif i == j:
        status = "same"
    elif np.max(abs(candidates[i]-candidates[j])/LIMIT) > 2*scale:
        status = "different"
    else:
        status = "overlap"
    return status, i, j


def work(root, inputs):
    states = {}
    for r in read(root/"resolution_full02/states.csv", inputs):
        if r["verified"] != "True":
            continue
        key = (r["model"], float(r["nu"]), r["level"])
        if key in states:
            raise ValueError("Duplicate state")
        states[key] = state(r)
    rows = defaultdict(list)
    for name in sorted({k[0] for k in states}):
        for r in read(root/"nested"/name/"steps.csv", inputs):
            if r["level"] == "1":
                if r["freq"] != "1024" or r["length"] != "6" or r["model"] != name:
                    raise ValueError("Wrong match grid")
                rows[name, float(r["nu"])].append(r)
    refs = {k: np.stack([state(r) for r in v]) for k, v in rows.items()}
    records = []
    for r in read(root/"impact_all/states.csv", inputs):
        if r["setting"] != "primary" or "archive" in (r["left"], r["right"]):
            continue
        left, right = r["left"], r["right"]
        name, x = r["model"], float(r["nu"])
        if r["verified"] != "True":
            continue
        a, b = states[name, x, left], states[name, x, right]
        values = refs.get((name, x), np.empty((0, 3)))
        hist = rows[name, x]
        shift = float(r["transport"])
        common = dict(left=left, right=right, name=name, nu=x, large=shift > float(r["resolution"]),
                      w1=shift, width=float(r["width"]), resolution=float(r["resolution"]),
                      pair=min(float(r[k]) for k in ("margin_a", "margin_b")) >= -1.e-5,
                      roots=len(values), mu_c_a=a[0], mu_c_b=b[0], nf_a=a[1], nf_b=b[1],
                      midpoint_a=a[2], midpoint_b=b[2])
        for scale in SCALES:
            status, i, j = match(a, b, values, scale)
            def fields(index, key):
                return hist[index][key] if index >= 0 else None
            records.append(dict(**common, scale=scale, status=status,
                                index_a=fields(i, "index"), index_b=fields(j, "index"),
                                ref_mu_c_a=fields(i, "mu_c"), ref_mu_c_b=fields(j, "mu_c"),
                                ref_margin_a=fields(i, "margin"), ref_margin_b=fields(j, "margin")))
    return records


def aggregate(records):
    group = defaultdict(list)
    for r in records:
        for x in (None, r["nu"]):
            group[r["left"], r["right"], r["scale"], x].append(r)
    for (a, b, scale, x), g in group.items():
        large = [r for r in g if r["large"]]
        current = dict(left=a, right=b, scale=scale, nu=x, n=len(g), large=len(large),
                       pair=sum(r["pair"] for r in g), pair_large=sum(r["pair"] for r in large),
                       mean=np.mean([r["w1"] for r in g]), median=np.median([r["w1"] for r in g]))
        for key in ("same", "different", "overlap", "left", "right", "none"):
            current["all_"+key] = sum(r["status"] == key for r in g)
            current["large_"+key] = sum(r["status"] == key for r in large)
        yield current


def rankings(root, global_scan, nodes, inputs):
    results = []
    for dev in ("ef23a5e", "1f0c22f"):
        f = global_scan/dev/"cases.jsonl.gz"
        inputs[str(f)] = digest(f)
        with gzip.open(f, "rt") as stream:
            ref = {}
            for line in stream:
                r = json.loads(line)
                key = (r["base"], r["nu"], r["id"])
                if key in ref:
                    raise ValueError("Duplicate row record")
                ref[key] = r
        if len(ref) != 84*60:
            raise ValueError("Incomplete independent comparison")
        for k in nodes:
            folder = root/("stock"+str(k))
            cfg = checked(folder, inputs)
            if cfg["nodes"] != [k] or cfg["level"] != "eighth":
                raise ValueError("Wrong intervention")
            for mode, base in [("put", "archive_matched"), ("restore", "eighth")]:
                sample = json.loads((folder/f"{mode}_{dev}.json").read_text())["probe"]["cases"]
                if len(set(r["id"] for r in sample)) != 60 or len(sample) != 60:
                    raise ValueError("Incomplete case set")
                for r in sample:
                    u = ref[base, k/10, r["id"]]
                    if any(r[key] != u[key] for key in ("prediction", "truth", "exact", "near")):
                        raise ArithmeticError("Alternative row replacement disagrees")
                    delta = max(abs(r[key]-u[key]) for key in ("score", "score_gap", "near_score_gap"))
                    if delta > 3.e-7:
                        raise ArithmeticError(f"Wrong intervention score {delta}")
                    results.append(dict(dev=dev, mode=mode, nu=k/10, id=r["id"], delta=delta,
                                        truth=r["truth"]["cascade"], winner=r["prediction"]["cascade"],
                                        exact=r["exact"], near=r["near"]))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--independent", type=Path)
    ap.add_argument("--nodes", nargs="+", type=int, default=[18, 19, 20, 28, 29])
    args = ap.parse_args()
    src = {}
    rows = work(args.root, src)
    checks = rankings(args.root, args.independent, args.nodes, src) if args.independent else []
    record(args.out, src, coordinates=COORDINATES, limits=LIMIT.tolist(), scales=SCALES,
           nodes=args.nodes if checks else [], setting="primary")
    write_csv(args.out/"assigned.csv", rows)
    summary = list(aggregate(rows))
    write_csv(args.out/"summary.csv", summary)
    if checks:
        write_csv(args.out/"checks.csv", checks)
        print("Independent ranks", len(checks), max(row["delta"] for row in checks))
    finish(args.out)
    for r in summary:
        if r["nu"] is None and r["scale"] == 1.:
            print(r["left"], r["right"], *(r[k] for k in
                  ("n", "large", "large_different", "large_same", "pair", "pair_large")))


if __name__ == "__main__":
    main()
