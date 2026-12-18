"""Generate a nonempty hybridization neighborhood and certify every physical mass exclusion."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from cascade_science.bath import hybridization
from cascade_science.ipt_box import I, SCALE
from cascade_science.ipt_neighborhood import exclusion, family
from cascade_science.radial import Hexagon
from cascade_science.thf_reference import Problem
from science_ipt_axis import configuration
from science_ipt_box import encode
from science_ipt_ctcheck import read
from science_ipt_nested import BETA
from science_ipt_runs import CONTROL, digest, prepare, json_dump
from science_ipt_weights import write_csv


def source(folder):
    r, = [r for r in read(folder/"steps.csv") if float(r["nu"]) == 2 and int(r["order"]) == 256]
    p = configuration(CONTROL, 6, Path("outputs/qmc"))[0]
    q = Problem(p, Hexagon(p, 640, False), BETA, 1024)
    with np.load(folder/"states.npz") as data:
        s = data["256"][int(r["index"])]
    level = float(r["mu_f"])-7*p.u*(2-float(r["shift"])/p.w)/8
    z = q.grid.z
    d = hybridization(q.lattice, z, float(r["mu_c"]), 1., level, s)[0]
    poles = np.r_[-np.geomspace(250, 1.e5, 150)[::-1], np.arange(-249.5, 250, .5),
                  np.geomspace(250, 1.e5, 150)]
    y = 1/(z[:, None]-poles)
    a = np.vstack((y.real, y.imag, np.ones(len(poles))*.01))
    b = np.r_[d.real, d.imag, .01*q.lattice.variance]
    x, _ = nnls(a, b)
    lines = [[str(float(t)), str(float(w))] for t, w in zip(poles, x, strict=True) if w > 0]
    case = dict(beta=str(Q(float(BETA))), u=str(p.u), mu="94.63273", shift=["0", "16"],
                norm=27, lines=lines)
    details = dict(mu_f=r["mu_f"], shift=r["shift"], n=r["nf"], variance=q.lattice.variance,
                   maximum_error=float(max(abs(y@x-d))), poles=len(lines), total=float(x.sum()))
    return case, details, d


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--case", type=Path, help="Use an exact fixed input instead of constructing a center")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--radius", type=Q, default=Q(1, 100000))
    ap.add_argument("--mu-radius", type=Q, default=Q(1, 1000))
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--mass-depth", type=int, default=5)
    ap.add_argument("--pieces", type=int, default=64)
    ap.add_argument("--denominator", type=int, default=8)
    ap.add_argument("--pair-relax", type=Q, default=Q(0))
    ap.add_argument("--sharpen", action="store_true")
    ap.add_argument("--center-only", action="store_true")
    a = ap.parse_args()
    hashes = {}
    if a.case:
        case, details, ref = json.loads(a.case.read_text()), {}, None
        hashes[str(a.case)] = digest(a.case)
    else:
        folder = a.root/"radial_pilot"/CONTROL
        case, details, ref = source(folder)
        for f in (folder/"states.npz", folder/"steps.csv"):
            hashes[str(f)] = digest(f)
    options = dict(count=a.count, depth=a.depth, mass_depth=a.mass_depth, pieces=a.pieces,
                   denominator=a.denominator, sharpen=a.sharpen)
    prepare(a.out, worker_seed=None, scale=SCALE, inputs=hashes, radius=str(a.radius), size=a.size,
            mu_radius=str(a.mu_radius), pair_relax=str(a.pair_relax), **options)
    json_dump(a.out/"case.json", case)
    d, center = family(case, a.size, a.radius, a.mu_radius)
    if ref is not None:
        if len(ref) < len(center):
            raise ValueError("Insufficient radial input")
        diff = [max((p.re-I.of(float(v.real))).radius(), (p.im-I.of(float(v.imag))).radius())
                for p, v in zip(center, ref[:a.size], strict=True)]
        if (Q(max(diff), SCALE) > a.radius or details["variance"] > case["norm"]**2
                or not 0 <= Q(details["shift"]) <= 16
                or abs(Q(details["mu_f"])-Q(case["mu"])) > a.mu_radius):
            raise ArithmeticError("Radial samples outside neighborhood")
        details["max_coordinate_e15"] = (max(diff)*10**15+SCALE-1)//SCALE
        json_dump(a.out/"check.json", details)
        print(details, flush=True)
    if a.center_only:
        return
    domain, rows, ok, errors = exclusion(d, pair_relax=a.pair_relax, **options)
    leaves = []
    for r in rows:
        item = dict(mt=encode(r["mt"]), n=encode(r["n"]), depth=r["depth"], reason=r["reason"])
        item["cells"] = [[x, y, method, encode(bound)] for x, y, method, bound in r["cells"]]
        leaves.append(item)
    json_dump(a.out/"proof.json", dict(scale=SCALE, domain={k: encode(v) for k, v in domain.items()},
                                        leaves=leaves, thermal={j: [encode(v) for v in e]
                                                                for j, e in errors.items()}))
    methods = Counter(c[2] for r in rows for c in r["cells"])
    reasons = Counter(r["reason"] for r in rows)
    gap = min((max(-v.b, v.a) for r in rows for _, _, _, v in r["cells"]), default=0)
    summary = dict(excluded=ok, slabs=len(rows), depth=max(r["depth"] for r in rows),
                   outside=reasons["outside"], unresolved=reasons["undecided"],
                   cells=sum(methods.values()), charge=methods["charge"],
                   mass_upper=methods["mass_upper"], mass_lower=methods["mass_lower"],
                   min_gap_q14=(10**14*gap)//SCALE)
    write_csv(a.out/"summary.csv", [summary])
    print(summary, flush=True)
    if not ok:
        raise SystemExit("Some subdomains were not excluded")


if __name__ == "__main__":
    main()
