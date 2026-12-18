"""A single bath orbital at fixed coupling, including the derivative in its spectral mass."""
import argparse
from dataclasses import asdict
from math import comb
from pathlib import Path

import numpy as np

from cascade_science.pole_response import PoleModel, one_sided
from science_ipt_runs import prepare
from science_ipt_weights import write_csv


CASES = [PoleModel(2, .39), PoleModel(3, .64), PoleModel(4, -.87), PoleModel(8, 1.36),
         PoleModel(8, 0., energy=0.), PoleModel(8, -1.36, energy=-.65)]
INDICES = [16, 32, 64, 128, 256, 512, 1024, 2048]
STRENGTH = .36
STEP = .01
SAMPLES = np.r_[0., STEP/np.array([8, 4, 2, 1])]
ETAS = [0., .25]
LOW = np.linspace(-1., 1., 17)


def sweep(q, j, representation):
    root = q.add(0., 0., representation)
    z = 1j*np.pi/q.beta
    keys = dict(case=j, flavors=q.flavors, mu=q.mu, n=root.n, pair=root.pair, c=root.c,
                background=q.energy, gap=(q.flavors-1)**2*(root.n**2-root.pair))
    high, low, matched = [], [], []
    for idx in INDICES:
        r = (2*idx+1)*np.pi/q.beta
        for sign in (1, -1):
            truth, approx = root.predicted(sign)
            fields = [root]+[q.add(sign*r, w, representation) for w in (*SAMPLES[1:], STRENGTH)]
            for eta in ETAS:
                raw = [t.high(r, eta) for t in fields]
                values = np.array([np.stack(row[:2]) for row in raw])
                cross = max(item[-1] for item in raw)
                fixed = values[-1]/STRENGTH
                increase = (values[-1]-values[0])/STRENGTH
                linear, order, lower = one_sided(values[:-1], STEP)
                for k, side in enumerate([1, -1]):
                    target = truth[k]-approx[k]
                    high.append(dict(**keys, index=idx, radius=r, sign=sign, side=side, eta=eta,
                                     exact_goal=truth[k], ipt_goal=approx[k], goal=target,
                                     fixed_exact=fixed[0, k], fixed_ipt=fixed[1, k],
                                     fixed=fixed[0, k]-fixed[1, k], added=increase[0, k]-increase[1, k],
                                     derivative_exact=linear[0, k], derivative_ipt=linear[1, k],
                                     derivative=linear[0, k]-linear[1, k], sensor=cross,
                                     resolution=order[:, k].max(), second=lower[:, k].max()))
        print("pole", representation, j, idx, high[-1]["derivative"], high[-1]["goal"], flush=True)
    for k, r in enumerate(LOW):
        fields = [root]+[q.add(float(r), w, representation) for w in (*SAMPLES[1:], STRENGTH)]
        for eta in ETAS:
            raw = [t.at(z, eta) for t in fields]
            cross = max(item[-1] for item in raw)
            values = np.array([row[:2] for row in raw])
            linear, order, lower = one_sided(values[:-1], STEP)
            a, b = linear
            error = a-b
            x, y = values[-1]
            low.append(dict(**keys, pos=k, energy=r, eta=eta, fixed=abs(x-y), exact=abs(x), ipt=abs(y),
                            dre=a.real, dim=a.imag, are=b.real, aim=b.imag, derivative=abs(error),
                            eom=cross, resolution=order.max(), second=lower.max()))
    for eta in ETAS:
        rows = [v for v in low if v["eta"] == eta]
        for degree in [1, 2, 4, 8]:
            # Equal-mass positive measures on the even and odd sites of a binomial stencil.
            indices = np.arange(0, 17, 16//degree)
            exactly = np.array([complex(rows[k]["dre"], rows[k]["dim"]) for k in indices])
            ipt = np.array([complex(rows[k]["are"], rows[k]["aim"]) for k in indices])
            coeff = np.array([(-1)**k*comb(degree, k) for k in range(degree+1)])/2**(degree-1)
            diffs = [coeff@LOW[indices]**order for order in range(degree)]
            if any(d != 0. for d in diffs):
                raise ArithmeticError("Moments of the signed perturbation did not cancel")
            a, b = coeff@exactly, coeff@ipt
            matched.append(dict(**keys, eta=eta, moments=degree, actual=abs(a), approx=abs(b),
                                error=abs(a-b), sensitivity=2*abs(coeff)@[rows[k]["resolution"] for k in indices]))
    return high, low, matched


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cases", nargs="+", type=int, choices=range(len(CASES)), default=list(range(len(CASES))))
    a = ap.parse_args()
    if len(a.cases) != len(set(a.cases)):
        ap.error("Repeated case")
    prepare(a.out, cases={j: asdict(CASES[j]) for j in a.cases}, indices=INDICES, etas=ETAS, units="U",
            strengths=[*SAMPLES, STRENGTH], energies=list(LOW), seed=None, fock_compare="N <= 4")
    full = [[], [], []]
    for j in a.cases:
        q = CASES[j]
        tables = sweep(q, j, "gt")
        other = sweep(q, j, "fock") if q.flavors <= 4 else None
        for k, (all_rows, table) in enumerate(zip(full, tables, strict=True)):
            for i, row in enumerate(table):
                if not np.isfinite(list(row.values())).all():
                    raise ArithmeticError("Non-finite probe")
                test = 0.
                if other is not None:
                    r = other[k][i]
                    test = max(abs(row[y]-r[y]) for y in row)
                all_rows.append(dict(**row, fock=bool(other), fock_error=test))
        print(j, "completed", flush=True)
        for name, rows in zip(["high", "low", "matched"], full, strict=True):
            write_csv(a.out/f"{name}_{j}.csv", [r for r in rows if r["case"] == j])
    for name, rows in zip(["high", "low", "matched"], full, strict=True):
        write_csv(a.out/(name+".csv"), rows)
    print(*map(len, full), flush=True)


if __name__ == "__main__":
    main()
