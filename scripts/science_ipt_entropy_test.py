"""Numerical exclusions for arbitrary internal spectra with a discrete charge cost."""
import argparse
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path

from cascade_science.charge_comparison import contrast, quartet_ceiling, split_ceiling
from cascade_science.entropy_contrast import ExactLine, oriented, second_difference, steps
from science_ipt_entropy_data import FILES, HASH, PRIMARY, ROOT, series, sides, windows
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv

GAP = Q("23.095")
FORMS = dict(span=((3, 7), (-1, 1)), left=((1, 3, 5), (1, -2, 1)),
             middle=((2, 4, 6), (1, -2, 1)), reflected=((5, 7, 9), (1, -2, 1)),
             reverse=((4, 6, 8), (1, -2, 1)))


def contrast_range(form, t0, t1, gap, j=0):
    ix, weights = FORMS[form]
    return contrast(tuple(Q(i, 10) for i in ix), weights, t0, t1, gap, j).fractions()


def disjoint(measured, interval):
    lo, hi = interval
    return max(Q(0), lo-measured, measured-hi)


def upper_cost(form, a, b, measured, j, steps=11):
    """Strict certificate at the right endpoint, inconclusive at the left one."""
    def excluded(k):
        return bool(disjoint(measured, contrast_range(form, a, b, k, j)))

    l, h = Q(0), GAP
    if not excluded(h):
        return None, None
    if excluded(l):
        return None, l
    for _ in range(steps):
        c = (l+h)/2
        if excluded(c):
            h = c
        else:
            l = c
    return l, h


def form_value(form, lo, hi, sign=1, j=0):
    ix, weights = FORMS[form]
    return sum(w*oriented(lo, hi, j+Q(i, 10), sign) for i, w in zip(ix, weights, strict=True))


def precise(**values):
    return {k: (str(v) if isinstance(v, Q) else v) for k, v in values.items()}


def witness(name, sign, lo, hi, j, form, projected):
    measured = form_value(form, lo, hi, sign, j)
    interval = contrast_range(form, lo.t, hi.t, GAP, j)
    lo_cost, hi_cost = (None, None)
    if j == 0 and not projected:
        lo_cost, hi_cost = upper_cost(form, lo.t, hi.t, measured, j)
    ix, weights = FORMS[form]
    norm = sum(abs(w) for w in weights)
    lipschitz = sum(abs(sum(weights[i+1:]))*Q(ix[i+1]-ix[i], 10) for i in range(len(ix)-1))
    gap = disjoint(measured, interval)
    tags = dict(name=name, sign=sign, j=j, form=form)
    row = dict(**tags, value=float(measured), low=float(interval[0]), high=float(interval[1]),
               distance=float(gap), error_mu=float(gap/(2*norm)),
               error_kappa=float(gap/(2*lipschitz)),
               inconclusive=None if lo_cost is None else float(lo_cost),
               excluded=None if hi_cost is None else float(hi_cost))
    evidence = precise(**tags, measured=measured, left=interval[0], right=interval[1],
                       outside=gap, inconclusive=lo_cost, excluded=hi_cost)
    return row, evidence


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--parts", type=int, default=512)
    ap.add_argument("--verify", type=Path)
    a = ap.parse_args()
    pairs = windows(series(a.root))
    settings = dict(source=FILES, zhang_xlsx=HASH, root=str(a.root), gap=str(GAP),
                    forms=FORMS, parts=a.parts, seed=None)
    prepare(a.out, **settings)
    points, ceilings, evidence = [], [], []
    line = lru_cache(maxsize=None)(ExactLine)
    for name, curves in pairs.items():
        lo, hi = map(line, curves)
        bound = None
        if name in PRIMARY:
            bound = split_ceiling(lo.t, hi.t, GAP, a.parts)
            can, coarse = quartet_ceiling(lo.t, hi.t, GAP)
        for sign in sides(name):
            count = min(4, int(min(sign*q.x[-1 if sign > 0 else 0] for q in curves)))
            if bound is not None:
                measured = second_difference(steps(lo, hi, 3, sign))
                gap = max(Q(0), measured-bound)
                ceilings.append(dict(name=name, sign=sign, measured=float(measured),
                                     canonical=float(can.fractions()[1]), coarse=float(coarse.fractions()[1]),
                                     fine=float(bound), distance=float(gap),
                                     error_mu=float(gap*(hi.t-lo.t)/8),
                                     error_kappa=float(gap*(hi.t-lo.t)/3)))
                evidence.append(precise(name=name, sign=sign, form="quartets",
                                        measured=measured, upper=bound, outside=gap))
            for j in range(count):
                for form in FORMS:
                    row, proof = witness(name, sign, lo, hi, j, form, name not in PRIMARY)
                    points.append(row)
                    evidence.append(proof)
            if name in PRIMARY:
                print(name, sign, "steps", count, "measured", round(float(measured), 5),
                      "ceiling", round(float(bound), 5), "outside", bool(gap), flush=True)
    write_csv(a.out/"contrasts.csv", points)
    write_csv(a.out/"quartets.csv", ceilings)
    json_dump(a.out/"evidence.json", evidence)
    if a.verify:
        for file in ("contrasts.csv", "quartets.csv", "evidence.json"):
            if digest(a.out/file) != digest(a.verify/file):
                raise ArithmeticError("Disagreement in "+file)
        print("Verified", len(evidence), "rational records")


if __name__ == "__main__":
    main()
