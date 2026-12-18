"""Try all quadratic channel weights, even chosen after seeing the CT-HYB observations."""
import argparse
import gzip
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning

from cascade_science.metric_witness import verify
from science_ipt_charge_transfer import (CENTERS, KEYS, MODELS, SCALE, WINDOW,
                                         collect, interval, library, point)
from science_ipt_runs import json_dump, digest, prepare
from science_ipt_weights import write_csv


def box(states, code, scale, broad):
    base, lo, hi = [], [], []
    for j in WINDOW:
        group = states[code, j]
        b = np.array(point(group[CENTERS[0]]))
        rows = group.values()
        nf = interval(rows)
        mc = [float(r["mu_c"]) for r in rows]
        s = []
        for r in rows:
            for k, err, bound in [("midpoint", "se_midpoint", "bound"), ("long", "se_long", "bound_long"),
                                  ("lp", "se_lp", "bound_lp")]:
                s.extend(float(r[k])+sign*(3*float(r[err])+float(r[bound])) for sign in [-1, 1])
            s.extend([float(r["projected"]), float(r["lattice"])-float(r["variation"]),
                      float(r["lattice"])+float(r["variation"])])
        delta = .003 if broad else 0.
        a = np.array([min(mc)-.5, nf[0], min(s)-delta])
        c = np.array([max(mc)+.5, nf[1], max(s)+delta])
        if not ((a <= b) & (b <= c)).all():
            raise ArithmeticError("Broken box")
        base.append(b)
        lo.append(b+scale*(a-b))
        hi.append(b+scale*(c-b))
    return np.array(base), np.array(lo), np.array(hi)


def matrices(affine):
    p = np.repeat(np.eye(5)[None], 3, axis=0)
    u = np.arange(-2, 3)
    if affine:
        p[0] -= .2+np.outer(u, u)/10
    return p


def exact_gaps(a, others, mixture, lower, upper, affine):
    """Exact minimum of the affine mixture on each independent channel box.

    Compute with the recorded binary floats as rationals. No LP software or
    floating-point optimization is used in the proof step.
    """
    def q(t):
        return Fraction(float(t))

    def project(values, k):
        if k or not affine:
            return values
        avg = sum(values)/5
        slope = sum(i*v for i, v in zip(range(-2, 3), values, strict=True))/10
        return [v-avg-i*slope for i, v in zip(range(-2, 3), values, strict=True)]

    support = [(i, q(t)) for i, t in enumerate(mixture) if t > 0.]
    mass = sum(t for _, t in support)
    answer = []
    for k in range(3):
        ax = project([q(v) for v in a[:, k]], k)
        constant = sum(v*v for v in ax)
        coef = [-2*v for v in ax]
        for i, t in support:
            bx = project([q(v) for v in others[i, :, k]], k)
            constant -= t*sum(v*v for v in bx)/mass
            coef = [c+2*t*v/mass for c, v in zip(coef, bx, strict=True)]
        value = constant+sum(c*q(lower[j, k] if c >= 0 else upper[j, k]) for j, c in enumerate(coef))
        answer.append(value/(5*Fraction(str(SCALE[k]))**2))
    return answer


def candidates(roots, names, mode, move, level):
    paths, index = [], []
    for shift in ([0, -1, 1] if move else [0]):
        for name, group in library(roots, names, level, mode, shift).items():
            for i, path in enumerate(group):
                index.append((name, shift, i))
                paths.append(path)
    return np.array(paths), index


def check(a, others, bounds, affine):
    lo, hi = bounds
    center, radius = (lo+hi)/2, (hi-lo)/2
    w, z, mix, upper, dual = verify(a/SCALE, others/SCALE, center/SCALE, radius/SCALE, matrices(affine))
    cert = exact_gaps(a, others, mix, lo, hi, affine)
    if not np.allclose([float(r) for r in cert], dual, atol=1.e-7, rtol=1.e-9):
        raise ArithmeticError("Exact witness mismatch")
    # Strict positive lower bounds exclude even ties. A negative feasible
    # upper bound gives an explicit way of recovering the correct candidate.
    status = "exclude" if min(cert) > 0 else "possible" if upper < -1.e-7 else "boundary"
    return status, w, z*SCALE, mix, upper, cert


def study(states, roots, names, target):
    counters = []
    results = []
    for level, move, pairs in [("axis1", False, False), ("axis1", True, False),
                               ("axis1", False, True), ("axis0", False, False),
                               ("axis2", False, False), ("axis3", False, False),
                               ("eighth", False, False)]:
        full, tags = candidates(roots, names, "all", move, level)
        if pairs:
            options, labels = candidates(roots, names, "pairs", move, level)
        else:
            options, labels = full, tags
        if not len(options):
            continue
        for code, affine in product(MODELS, (False, True)):
            name = MODELS[code]
            truth = [i for i, tag in enumerate(tags) if tag[0] == name]
            competitors = [i for i, tag in enumerate(labels) if tag[0] != name]
            rivals = options[competitors]
            if not truth:
                continue
            # On an exactly generated point from this model there must be no strict exclusion.
            a = full[truth[0]]
            control, *_ = check(a, rivals, (a, a), affine)
            if control == "exclude":
                raise ArithmeticError("Synthetic identity rejected")
            for scale, broad in [(0., False), (.5, False), (1., False), (2., False), (1., True)]:
                base, lo, hi = box(states, code, scale, broad)
                tag = dict(level=level, shift=move, competitors="pairs" if pairs else "all",
                           code=code, affine=affine, scale=scale, broad=broad)
                info = dict(**tag, truth=len(truth), rivals=len(rivals),
                            models=len({labels[k][0] for k in competitors}), control=control)
                points = []
                for i in truth:
                    a = full[i]
                    status, w, z, mix, upper, exact = check(a, rivals, (lo, hi), affine)
                    lower = float(min(exact))
                    support = np.flatnonzero(mix > 0)
                    witness = [dict(model=labels[competitors[t]], probability=mix[t],
                                    values=rivals[t].tolist()) for t in support]
                    row = dict(**tag, target=tags[i], path=a.tolist(), status=status, point=base.tolist(),
                               lo=lo.tolist(), hi=hi.tolist(), weights=w.tolist(), trial=z.tolist(),
                               max_difference=upper, witness=witness, gaps=list(map(str, exact)))
                    target.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
                    points.append((lower, upper, w, status, len(witness)))
                best = min(points, key=lambda v: v[0])
                mode = ("exclude" if all(v[3] == "exclude" for v in points)
                        else "possible" if any(v[3] == "possible" for v in points) else "boundary")
                results.append(dict(**info, status=mode, lower=best[0], upper=best[1], support=best[4],
                                    **{"weight_"+k: v for k, v in zip(KEYS, best[2], strict=True)}))
                counters.append(len(truth))
    return results, sum(counters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    files = {}
    states, roots, names = collect(args.root, files)
    prepare(args.out, inputs=files, keys=KEYS, scales=SCALE.tolist(), window=WINDOW, seed=None)
    with gzip.open(args.out/"proofs.jsonl.gz", "xt", encoding="utf8") as output:
        data, n = study(states, roots, names, output)
    write_csv(args.out/"summary.csv", data)
    print(len(data), n, flush=True)
    json_dump(args.out/"digest.json", {p.name: digest(p) for p in sorted(args.out.iterdir())})


if __name__ == "__main__":
    main()
