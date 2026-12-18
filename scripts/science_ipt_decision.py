"""Distinguish parameter steps and numerical changes on identical supports."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from cascade_science.cascade_signal import edges
from science_ipt_impact import SETTINGS, fetch, read_bank
from science_ipt_observable_bank import ENERGY, NU
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv


def distances(a, b, dw):
    return np.sum(abs(a-b), axis=-1)*dw


def masks(bank, physical, increments):
    v = bank.ok
    if physical:
        v = v & (bank.margin >= -1.e-5)
    x = bank.observed.cdf
    if increments:
        return np.diff(x, axis=1), v[:, 1:] & v[:, :-1]
    return x, v


def verify(a, b, dw, width):
    """Cross-check on the same midpoint discretization using a weighted sample CDF."""
    mid = ENERGY[abs(ENERGY) <= width][:-1]+dw/2
    d = distances(a, b, dw)
    cases = np.unique(np.r_[np.linspace(0, d.size-1, 103).astype(int), np.argsort(d.ravel())[-20:]])
    def mass(x):
        return np.maximum(0., np.diff(np.r_[0., x, 1.]))
    err = []
    for k in cases:
        i = np.unravel_index(k, d.shape)
        known = wasserstein_distance(mid, mid, mass(a[i]), mass(b[i]))
        err.append(abs(d[i]-known))
    if max(err) > 2.e-10:
        raise ValueError("Independent transport disagrees")
    return dict(points=len(err), maximum=max(err))


def neighbors(p, labels, a, b, ma, mb, dw, tag, table, examples):
    d0 = distances(a, b, dw)
    for (name, step), pairs in edges(p).items():
        left, right = np.array(pairs).T
        source, other = np.r_[left, right], np.r_[right, left]
        use = ma[source] & mb[source] & mb[other]
        direct = d0[source]
        sep = distances(b[source], b[other], dw)
        wrong = distances(a[source], b[other], dw)
        if (np.max(abs(direct-wrong)-sep) > 1.e-10 or np.max(sep-wrong-direct) > 1.e-10):
            raise ArithmeticError("Triangle inequality failed")
        ok = 2*direct < sep
        reversal = wrong < direct
        if ((ok & reversal).any() or not use.any()):
            raise ArithmeticError("Separation or support failure")
        k = dict(**tag, parameter=name, step=step)
        table.append(dict(**k, all=use.size, observed=use.sum(), guaranteed=(use & ok).sum(),
                          reversed=(use & reversal).sum(), ties=(use & (wrong == direct)).sum(),
                          p50_numeric=np.median(direct[use]), p50_parameter=np.median(sep[use]),
                          p95_numeric=np.quantile(direct[use], .95),
                          affected=int(sum((use & reversal).any(axis=1)))))
        for j, k0 in enumerate(np.argsort(np.where(use, direct-wrong, -np.inf).ravel())[-3:]):
            ix = np.unravel_index(k0, direct.shape)
            i, u = ix
            examples.append(dict(**k, source=labels[source[i]], competitor=labels[other[i]],
                                 nu=NU[u]+(.05 if tag["steps"] else 0), own=direct[ix],
                                 alt=wrong[ix], sep=sep[ix], index=j))


def known_entries(a, b, ma, mb, dw, width, tag, labels, bounds):
    """Full expected distance to each library entry, with adversarial unobserved terms."""
    n = len(a)
    cost = np.zeros((n, n))
    low = np.zeros_like(cost)
    missing = np.zeros((n, n), int)
    for j in range(a.shape[1]):
        v = ma[:, j, None] & mb[:, j]
        d = dw*cdist(a[:, j], b[:, j], "cityblock")
        cost += d
        low += np.where(v, d, 0.)
        missing += ~v
    diameter = (4 if tag["steps"] else 2)*width
    high = low+diameter*missing
    if np.any(high+1.e-9 < cost) or np.any(low > cost+1.e-9):
        raise ArithmeticError("Cost outside support envelope")
    for i in range(n):
        # The selection and its certificate are computed before looking at the label.
        w = np.argmin(cost[i])
        cert = np.argmin(high[i])
        competitor = np.min(np.delete(low[i], cert))
        decided = high[i, cert] < competitor
        if decided and cert != w:
            raise ArithmeticError("Certificate excludes an observed admissible completion")
        margin = np.min(np.delete(low[i], w))-low[i, w]
        unknown = missing[i, w]
        bound = max(0., margin/unknown) if unknown else (diameter if margin > 0 else 0.)
        shared = ma[i] & mb.all(axis=0)
        safe = ""
        if shared.any():
            fixed = cdist(a[i, shared].ravel()[None], b[:, shared].reshape(n, -1), "cityblock")
            safe = labels[int(fixed.argmin())]
        bounds.append(dict(**tag, source=labels[i], winner=labels[w], covered=int(shared.sum()),
                           common_winner=safe, guarantee=bool(decided), missing=int(unknown),
                           cost_cap=bound, cert_winner=labels[cert] if decided else "",
                           diameter=diameter, competitors=int((low[i] <= high[i].min()).sum())-1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--banks", type=Path, nargs="+", default=[Path("outputs/instruments")])
    p.add_argument("--pairs", nargs="+", default=["cpu,fp64", "cpu,eighth", "hybrid,half",
                   "half,quarter", "quarter,eighth", "eighth,reduced", "reduced,sixteenth",
                   "sixteenth,narrow", "eighth,narrow"])
    p.add_argument("--setting", choices=SETTINGS, default="primary")
    a = p.parse_args()
    labels, params, files, sources = fetch(a.banks)
    pairs = [tuple(k.split(",")) for k in a.pairs]
    if any(v == "archive" for pair in pairs for v in pair):
        p.error("Need checked model states")
    key, width, mix = SETTINGS[a.setting]
    prepare(a.out, inputs=sources, setting=a.setting, pairs=pairs, seed=None)
    table, bounds, examples, verify_rows = [], [], [], []
    for l, r in pairs:
        left, right = [read_bank(files[tag], key, width, mix) for tag in (l, r)]
        if not left.present.all() or not right.present.all():
            raise ValueError("Grid incomplete, restrict the comparison explicitly")
        dw = left.observed.dw
        verify_rows.append(dict(left=l, right=r, **verify(left.observed.cdf, right.observed.cdf, dw, width)))
        for physical in (False, True):
            for delta in (False, True):
                x, ma = masks(left, physical, delta)
                y, mb = masks(right, physical, delta)
                for i, j, u, v, mu, mv in ((l, r, x, y, ma, mb), (r, l, y, x, mb, ma)):
                    tag = dict(left=i, right=j, pair_filter=physical, steps=delta)
                    neighbors(params, labels, u, v, mu, mv, dw, tag, table, examples)
                    known_entries(u, v, mu, mv, dw, width, tag, labels, bounds)
        print(l, r, len(bounds), flush=True)
    for name, rows in (("steps", table), ("bounds", bounds), ("examples", examples),
                       ("verify", verify_rows)):
        write_csv(a.out/(name+".csv"), rows)
    json_dump(a.out/"digest.json", {p.name: digest(p) for p in sorted(a.out.glob("*.csv"))})


if __name__ == "__main__":
    main()
