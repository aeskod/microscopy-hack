"""Thermal-error certificates for positive compression of the *frozen* rational baths."""
import argparse
from fractions import Fraction as Q
import json
from math import ceil
from pathlib import Path

import numpy as np

from cascade_science.bath_projection import delta, estimate, geometric, greedy
from cascade_science.thermal_distance import distance, measure
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv


SIZES = (1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20)
ORDERS = (1, 2, 3, 4)
UNIT = 10**18


def proposals(beta, target, powers):
    for power in powers:
        for shifts, rule in greedy(target, beta, max(SIZES), power):
            if len(shifts) in SIZES:
                yield f"rational_{power:g}", len(shifts), list(map(float, shifts)), rule
    for order in ORDERS:
        yield "cells", order, [], geometric(target, beta, order)


def bound(beta, target, rule):
    if sum(w for _, w in target) != sum(w for _, w in rule):
        raise ArithmeticError("Inexact zeroth moment")
    b = distance(beta, target, rule)
    return dict(l2_q18=ceil(b.ordinary*UNIT), power=b.exponent, l1_q18=ceil(b.weighted*UNIT),
                n_q18=ceil(b.charge*UNIT), green_q18=ceil(b.matsubara*UNIT))


def analyze(src, out, powers):
    tag = src.stem
    r = json.loads(src.read_text())
    beta, target = Q(r["beta"]), measure(r["bath"])
    rows, rules = [], []
    z = 1j*(2*np.arange(512)+1)*np.pi/float(beta)
    for method, k, shifts, rule in proposals(beta, target, powers):
        info = bound(beta, target, rule)
        pole_values = [[str(e), str(w)] for e, w in rule]
        rules.append(dict(method=method, k=k, scales=shifts, poles=pole_values, certificate=info))
        err = abs(delta(target, z)-delta(rule, z))
        rows.append(dict(target=tag, original=len(target), method=method, k=k, poles=len(rule),
                         mass=float(sum(w for e, w in rule)), numerical=estimate(beta, target, rule, 28),
                         refined=estimate(beta, target, rule, 52), matsubara512=max(err),
                         first=err[0], **info))
        if max(err) > info["l1_q18"]/UNIT+1.e-10:
            raise ArithmeticError("Direct numerical check failed")
    json_dump(out/(tag+".json"), dict(source=str(src), sha256=digest(src), rules=rules))
    return rows


def verify(folder, sources, powers):
    """Recompute all enclosures without reading any trial green functions or shifts."""
    expected = [(f"rational_{p:g}", k) for p in powers for k in SIZES]+[("cells", k) for k in ORDERS]
    rows = []
    for src in sources:
        data = json.loads((folder/(src.stem+".json")).read_text())
        r = json.loads(src.read_text())
        if data["sha256"] != digest(src) or [(v["method"], v["k"]) for v in data["rules"]] != expected:
            raise ValueError("Changed input or missing comparisons")
        for q in data["rules"]:
            target, rule = measure(r["bath"]), measure(q["poles"])
            if q["method"] != "cells" and len(rule) > 2*q["k"]+1:
                raise ValueError("Too many poles")
            evidence = bound(Q(r["beta"]), target, rule)
            if evidence != q["certificate"]:
                raise ArithmeticError("Changed thermal enclosure")
            rows.append(dict(target=src.stem, original=len(target), method=q["method"], k=q["k"],
                             poles=len(rule), **evidence))
        print("verified", src.stem, len(data["rules"]), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--replay", type=Path)
    ap.add_argument("--powers", nargs="+", type=float, default=[0., .25])
    a = ap.parse_args()
    if (len({f"{p:g}" for p in a.powers}) != len(a.powers)
            or not all(0 <= p < 1 for p in a.powers)):
        ap.error("Use different powers between 0 inclusive and 1 exclusive")
    sources = [p for group in ("ipt_controls", "ipt_eta") for p in sorted((Path("examples")/group).glob("*.json"))]
    if len({p.stem for p in sources}) != 14 or len(sources) != 14:
        raise ValueError("Expected the 14 frozen rational inputs")
    paths = sources+([a.replay/(p.stem+".json") for p in sources] if a.replay else [])
    prepare(a.out, inputs={str(f): digest(f) for f in paths}, seed=None, sizes=SIZES, order=ORDERS,
            powers=a.powers, units="meV", replay=str(a.replay) if a.replay else None)
    rows = []
    if a.replay:
        rows = verify(a.replay, sources, a.powers)
    else:
        for path in sources:
            rows.extend(analyze(path, a.out, a.powers))
            print("enclosed", path.stem, len(rows), flush=True)
    write_csv(a.out/"bounds.csv", rows)
    for method in sorted({v["method"] for v in rows}):
        for k in sorted({v["k"] for v in rows if v["method"] == method}):
            group = [v for v in rows if v["method"] == method and v["k"] == k]
            print(method, k, len(group), "poles", min(v["poles"] for v in group), max(v["poles"] for v in group),
                  "n", max(v["n_q18"] for v in group)/UNIT, "G", max(v["green_q18"] for v in group)/UNIT)


if __name__ == "__main__":
    main()
