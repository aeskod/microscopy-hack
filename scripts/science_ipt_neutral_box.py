"""Uniform temperature extension of the half-filled THF + IPT exclusion.

Use a disjoint closed-box cover (interiors disjoint) with rational endpoints.
The search decides only where to subdivide. Every final cell is verified.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from functools import lru_cache
import json
from pathlib import Path

from cascade_science.neutrality import I, ONE, bath_bounds, certify, material
from science_ipt_ctcheck import read
from science_ipt_neutrality import INPUT, GRID, down, up
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv


def cover(boxes, beta_range, u_range):
    """Independent check of disjoint interiors, inclusion and exact total area."""
    target = (beta_range[1]-beta_range[0])*(u_range[1]-u_range[0])
    area = Q(0)
    events = defaultdict(list)
    for a, b, c, d in boxes:
        if not (beta_range[0] <= a < b <= beta_range[1] and u_range[0] <= c < d <= u_range[1]):
            raise ValueError("Cell extends beyond requested rectangle")
        area += (b-a)*(d-c)
        events[a].append((1, c, d))
        events[b].append((-1, c, d))
    if area != target or not events:
        raise ValueError("Areas differ")
    active = set()
    for x in sorted(events):
        for side, c, d in sorted(events[x]):
            if side < 0:
                active.remove((c, d))
            else:
                if (c, d) in active:
                    raise ValueError("Duplicated cell")
                active.add((c, d))
        if x < beta_range[1]:
            start = u_range[0]
            for c, d in sorted(active):
                if c != start:
                    raise ValueError("Gap or overlap")
                start = d
            if start != u_range[-1]:
                raise ValueError("Incomplete sweep")
    if active:
        raise ValueError("Cells survived last face")


def job(inputs):
    row, n, options, old = inputs
    mat = material(row, n, options["parts"], options["bins"])
    betas, us = [tuple(map(Q, options[key])) for key in ("beta", "u")]

    @lru_cache(maxsize=64)
    def grid(a, b):
        return bath_bounds(mat, I.of(a, b), ONE, options["terms"])

    result = []

    def issue(a, b, c, d, split):
        g = grid(a, b)
        r = certify(mat, g, I.of(c, d))
        if down(r["gap"]) <= 0 and split:
            # Relative widths decide refinement, never the result at a point.
            if (b-a)*c*8 >= a*(d-c) and (b-a)*512 > a:
                mid = (a+b)/2
                issue(a, mid, c, d, True)
                issue(mid, b, c, d, True)
                return
            if d-c > Q(1, 2):
                mid = (c+d)/2
                issue(a, b, c, mid, True)
                issue(a, b, mid, d, True)
                return
        result.append(dict(family=row["family"], length=n, beta0=str(a), beta1=str(b),
                           u0=str(c), u1=str(d), ell=up(g.ell), atomic=up(r["atomic"]),
                           cap=up(r["cap"]), b=down(r["b"]), moment=up(r["moment"]),
                           gap=down(r["gap"])))

    if old is None:
        issue(*betas, *us, True)
    else:
        for r in old:
            issue(*(Q(r[f]) for f in ("beta0", "beta1", "u0", "u1")), False)
        if list(old) != [{k: str(v) for k, v in r.items()} for r in result]:
            raise ArithmeticError("Changed row")
    cover([tuple(Q(r[k]) for k in ("beta0", "beta1", "u0", "u1")) for r in result], betas, us)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--parts", type=int, default=384)
    ap.add_argument("--bins", type=int, default=12)
    ap.add_argument("--terms", type=int, default=160)
    ap.add_argument("--beta", nargs=2, default=[".25", "2"])
    ap.add_argument("--u", nargs=2, default=["30", "100"])
    ap.add_argument("--lengths", nargs="+", type=int, default=[6, 12, 24, 0])
    ap.add_argument("--families", nargs="+")
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    if not 1 <= a.workers <= 12:
        ap.error("Choose 1–12 CPU processes")
    rows = {r["family"]: r for r in read(INPUT)}
    groups = {}
    if a.replay:
        params = json.loads((a.out/"run.json").read_text())["settings"]
        if params["table"] != digest(INPUT) or params["scale"] != GRID:
            raise ValueError("Changed inputs")
        for entry in read(a.out/"proof.csv"):
            groups.setdefault((entry["family"], int(entry["length"])), []).append(entry)
    else:
        params = dict(beta=a.beta, u=a.u, parts=a.parts, bins=a.bins, terms=a.terms, lengths=a.lengths,
                      families=a.families or list(rows), table=digest(INPUT), scale=GRID, gamma=[0, 1])
    lo, hi = map(Q, params["u"])
    start, end = map(Q, params["beta"])
    if (not (0 < lo < hi and 0 < start < end and end*hi < 256 and 1 <= params["terms"] <= 4096)
            or params["gamma"] != [0, 1] or not 1 <= params["bins"] <= 256):
        raise ValueError("Invalid parameter range")
    keys = [(f, n) for f in params["families"] for n in params["lengths"]]
    if (not keys or len(set(keys)) != len(keys) or (a.replay and set(keys) != groups.keys())):
        raise ValueError("Missing or duplicate problems")
    if not a.replay:
        prepare(a.out, **params, workers=a.workers, rng=None)
    jobs = [(rows[f], n, params, groups.get((f, n))) for f, n in keys]
    combined, worst = [], []
    with ProcessPoolExecutor(a.workers) as pool:
        for (name, n), pieces in zip(keys, pool.map(job, jobs), strict=True):
            combined.extend(pieces)
            item = min(pieces, key=lambda r: r["gap"])
            worst.append(dict(**item, cells=len(pieces)))
            print(name, n, len(pieces), item["gap"], flush=True)
    summary = dict(panels=len(keys), cells=len(combined), rejected=sum(v["gap"] <= 0 for v in combined),
                   minimum=min(v["gap"] for v in combined))
    if not a.replay:
        write_csv(a.out/"proof.csv", combined)
        write_csv(a.out/"worst.csv", worst)
        json_dump(a.out/"summary.json", summary)
    elif summary != json.loads((a.out/"summary.json").read_text()):
        raise ArithmeticError("Changed table")
    print(summary, flush=True)
    if summary["rejected"]:
        raise SystemExit("Nonpositive proof margins")


if __name__ == "__main__":
    main()
