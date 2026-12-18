"""Worst-case control of affine calibration, smoothing and unknown electrical backgrounds."""
import argparse
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from cascade_science.charge_shape import check_lp, curvature_bounds, independent_edges, minimax
from cascade_science.entropy_contrast import ExactLine, oriented, second_difference
from science_ipt_entropy_data import FILES, HASH, PRIMARY, ROOT, series, sides, windows
from science_ipt_entropy_test import GAP
from science_ipt_runs import json_dump, prepare
from science_ipt_weights import write_csv

XS = tuple(Q(i, 10) for i in range(1, 10))
LEFT = XS[0:5:2]


def remap(lo, hi, sign):
    """Sensitivity of the data, as distinct from the rigorous bounds on the model."""
    x = np.array([.1, .3, .5, .7, 1.])*sign
    rows = []
    for delta in (0., .02, .05):
        offsets = np.linspace(-delta, delta, 41) if delta else [0.]
        scales = 1+np.linspace(-delta, delta, 21) if delta else [1.]
        for curve in (lo, hi):
            # Integrate the calibrated potential from the shifted reference at each T.
            mu = np.array([sign*curve.relative(x, o, b) for o in offsets for b in scales])
            rows.append(np.stack([mu[:, 3], mu[:, 0]-2*mu[:, 1]+mu[:, 2],
                                  mu[:, 3]-(mu[:, 1]+mu[:, 4])/2], axis=1))
        common = rows[-1]-rows[-2]
        low = rows[-1].min(axis=0)-rows[-2].max(axis=0)
        high = rows[-1].max(axis=0)-rows[-2].min(axis=0)
        for k, target in enumerate(("du07", "left", "chord")):
            yield dict(delta=delta, target=target, same_lo=common[:, k].min(),
                       same_hi=common[:, k].max(), different_lo=low[k], different_hi=high[k])


def shift_to_zero(lo, hi, sign):
    def at(o, p):
        return float(sign*(hi.relative(.7*sign, p)-lo.relative(.7*sign, o)))
    entries = []
    for label, m, n in (("common", 1, 1), ("opposite", 1, -1), ("cold", 1, 0), ("hot", 0, 1)):
        grid = np.linspace(-.09, .09, 181)
        v = [at(m*q, n*q) for q in grid]
        roots = [brentq(lambda q: at(m*q, n*q), a, b)
                 for a, b, x, y in zip(grid[:-1], grid[1:], v[:-1], v[1:], strict=True) if x*y <= 0]
        entries.append(dict(case=label, zero=min(roots, key=abs) if roots else None,
                            low=min(v), high=max(v)))
    return entries


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--bins", type=int, nargs=2, default=(20, 8))
    a = ap.parse_args()
    pairs = windows(series(a.root))
    prepare(a.out, sources=FILES, zhang_xlsx=HASH, root=str(a.root), gap=str(GAP),
            bins=a.bins, steps=list(map(str, XS)), seed=None)
    models, evidence, remaps, zeros = [], [], [], []
    for name in PRIMARY:
        refs = pairs[name]
        lo, hi = map(ExactLine, refs)
        for sign in sides(name):
            meta = dict(name=name, sign=sign)
            remaps.extend(dict(**meta, **r) for r in remap(*refs, sign))
            zeros.extend(dict(**meta, **r) for r in shift_to_zero(*refs, sign))
        for delta in (Q(0), Q(".02"), Q(".05")):
            cfg = dict(shift=delta, stretch=delta, bins=a.bins)
            k = curvature_bounds(LEFT, hi.t, GAP, **cfg)-curvature_bounds(LEFT, lo.t, GAP, **cfg)
            cold, hot = [independent_edges(XS, q.t, GAP, **cfg) for q in (lo, hi)]
            edges = tuple(y-x for x, y in zip(cold, hot, strict=True))
            for sign in sides(name):
                data = tuple(oriented(lo, hi, x, sign) for x in XS)
                obs = second_difference(data[0:5:2])
                fit = minimax(XS, data, edges)
                sol = check_lp(XS, data, edges, fit)
                meta = dict(name=name, sign=sign, shift=float(delta), scale_error=float(delta))
                rows = dict(**meta, observed=float(obs), low=float(k.lo), high=float(k.hi),
                            gap=float(max(Q(0), k.lo-obs, obs-k.hi)), uniform_error=float(fit.error),
                            residual_mu=float(fit.error/2), lp_error=sol-float(fit.error),
                            i0=fit.above[0]+1, i1=fit.above[1]+1, j0=fit.below[0]+1, j1=fit.below[1]+1,
                            slope=float(fit.slope))
                models.append(rows)
                evidence.append(dict(**meta, data=list(map(str, data)), interval_K=[str(k.lo), str(k.hi)],
                                     edges=[[str(z.lo), str(z.hi)] for z in edges],
                                     error=str(fit.error), slope=str(fit.slope),
                                     realization=list(map(str, fit.closest))))
                print(name, sign, float(delta), np.round([rows[s] for s in
                      ("observed", "low", "high", "uniform_error", "slope")], 6), flush=True)
    write_csv(a.out/"models.csv", models)
    write_csv(a.out/"data_registration.csv", remaps)
    write_csv(a.out/"zero_shift.csv", zeros)
    json_dump(a.out/"witness.json", evidence)


if __name__ == "__main__":
    main()
