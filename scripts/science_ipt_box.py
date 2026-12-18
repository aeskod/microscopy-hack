"""Enclose stationary continuous IPT roots for rational two-level baths."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

from cascade_science.ipt_box import Data, I, SCALE, certificate, example
from cascade_science.two_pole import Bath, Problem
from science_ipt_ctcheck import read
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv


def serialize(d, center, radii):
    # Exact rational input centers. Use decimal source parameters when available.
    def center_of(x):
        return str(Q(x.a+x.b, 2*SCALE))
    return dict(beta=center_of(d.beta), u=center_of(d.u), mu=center_of(d.mu), shift=center_of(d.shift),
                e0=str(d.energy[0]), e1=str(d.energy[1]), v0=str(d.coupling[0]), v1=str(d.coupling[1]),
                mt=str(center[0]), x=str(center[1]), dm=str(radii[0]), dx=str(radii[1]))


def controls():
    for simple in (False, True):
        for local in (False, True):
            d, center, radii = example(local=local, simple=simple)
            row = serialize(d, center, radii)
            # Preserve declared decimal inputs, rather than their dyadic enclosures.
            if simple:
                row.update(beta="1", u="58.16", mu="94", shift="0" if local else "15")
            else:
                row.update(beta="1.00038949325393", u="58.16", mu="93.78905364951",
                           shift="0" if local else "15.07406409048")
            yield dict(nu="2", k="rounded" if simple else "near", convention="local" if local else "bare",
                       root="0", **row)


def inputs(ritz):
    source = {(r["nu"], r["k"]): r for r in read(ritz/"exact.csv")}
    seen = set()
    for r in read(ritz/"fixed.csv"):
        key = {k: r[k] for k in ("nu", "k", "convention", "root")}
        if r["root"] == "" or tuple(key.values()) in seen:
            continue
        seen.add(tuple(key.values()))
        data = source[r["nu"], r["k"]]
        fields = {k: data[k] for k in ("beta", "u", "mu", "shift", "e0", "e1", "v0", "v1")}
        if r["convention"] == "local":
            fields["shift"] = "0"
        b = Bath(np.array([float(fields[k]) for k in ("e0", "e1")]),
                 np.array([float(fields[k])**2 for k in ("v0", "v1")]))
        p = Problem(8, float(data["beta"]), float(data["u"]), float(data["mu"]), b, float(fields["shift"]))
        mt, _, _ = p.weiss(float(r["n"]))
        yield dict(**key, **fields, mt=str(mt), x=r["c"], dm="1e-7", dx="1e-7")


def verify(r, levels):
    d = Data(*(I.of(r[k]) for k in ("beta", "u", "mu", "shift")),
             (Q(r["e0"]), Q(r["e1"])), (Q(r["v0"]), Q(r["v1"])))
    return certificate(d, (r["mt"], r["x"]), (r["dm"], r["dx"]), levels)


def encode(v):
    if isinstance(v, I):
        return [v.a, v.b]
    if isinstance(v, list):
        return [encode(x) for x in v]
    return v


def report(r, info, err):
    label = {k: r[k] for k in ("nu", "k", "convention", "root")}
    label.update(inside=bool(info and info["inside"]), excluded=bool(info and info["excluded"]), error=err)
    # Human-readable bounds are rounded outwards to 14 decimal places.
    factor = 10**14
    for name in ("n", "pair", "margin"):
        v = info[name] if info else None
        label[name+"_lo_q14"] = v.a*factor//SCALE if v else None
        label[name+"_hi_q14"] = -((-v.b*factor)//SCALE) if v else None
    label["max_radius_q14"] = -((-max(x.radius() for x in info["image"])*factor)//SCALE) if info else None
    return label


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    p = ap.add_mutually_exclusive_group()
    p.add_argument("--ritz", type=Path)
    p.add_argument("--from-csv", type=Path, help="Replay exact inputs of a previous calculation")
    ap.add_argument("--levels", type=int, default=52)
    ap.add_argument("--k", type=int, nargs="+")
    a = ap.parse_args()
    files = []
    if a.from_csv:
        files = [a.from_csv]
        rows = read(a.from_csv)
    elif a.ritz:
        files = [a.ritz/"exact.csv", a.ritz/"fixed.csv"]
        rows = list(inputs(a.ritz))
    else:
        rows = list(controls())
    if a.k:
        rows = [r for r in rows if r["k"] in set(map(str, a.k))]
    if not rows or not 7 <= a.levels <= 64:
        ap.error("Nonempty finite inputs and 7..64 levels required")
    prepare(a.out, inputs={str(f): digest(f) for f in files}, seed=None, levels=a.levels, scale=SCALE)
    write_csv(a.out/"input.csv", rows)
    results, details = [], []
    for r in rows:
        try:
            info = verify(r, a.levels)
            result = report(r, info, "")
        except (ArithmeticError, ValueError) as exc:
            info = {}
            result = report(r, None, str(exc))
        results.append(result)
        details.append({k: encode(v) for k, v in info.items()})
        print(len(results), *list(result.values())[:7], result["margin_hi_q14"], flush=True)
    write_csv(a.out/"results.csv", results)
    json_dump(a.out/"proofs.json", dict(scale=SCALE, intervals=details))
    print(Counter((r["convention"], r["k"], r["inside"], r["excluded"]) for r in results))


if __name__ == "__main__":
    main()
