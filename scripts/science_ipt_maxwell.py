"""Check existence of a common free energy for mu and the local interaction density."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from cascade_science.exact_impurity import solve
from cascade_science.thf_reference import Problem
from science_ipt_axis import configuration
from science_ipt_runs import CONTROL, KB, prepare, json_dump
from science_ipt_weights import write_csv


def conjugate(n, pair):
    """One half of <(N_f - 4)^2>, with eight equal flavors."""
    return 28*(pair-n) + 8


def exact_control(u, mu, beta, step):
    def impurity(du, dm):
        r = solve(8, beta, u+du, mu+dm, 0., 2.)
        return np.array([8*r.n-4, conjugate(r.n, r.pair)])
    left = -(impurity(step, 0)[0]-impurity(-step, 0)[0])/(2*step)
    right = (impurity(0, step)[1]-impurity(0, -step)[1])/(2*step)
    return dict(mu=mu, step=step, minus_dN_dU=left, dX_dmu=right, discrepancy=left-right)


def stencil(p, lat, beta, size, gamma, convention, nu, reverse=False):
    def run(dnu, du, initial):
        obj = Problem(replace(p, u=p.u+du), lat, beta, size, gamma, convention)
        state, row, _ = obj.solve(nu+dnu, initial, mix=.2, maxit=450, tol=5e-9)
        if not row["converged"]:
            raise RuntimeError("Unresolved stencil")
        y = np.array([row["mu"], conjugate(row["nf"], row["pair"]), row["margin"], row["ds"]])
        return state, y

    center, c = run(0., 0., None)
    for step in (.01, .005, .0025, .00125):
        h = step*20
        offsets = [(step, 0.), (-step, 0.), (0., h), (0., -h)]
        vals = []
        for x, u in offsets:
            near, v = run(x, u, center)
            if reverse:
                back = run(0., 0., near)[1]
                if max(abs(back-c)) > 1e-5:
                    raise RuntimeError("Return path selects another state")
            vals.append(v)
        a, b, q, r = vals
        left = (q[0]-r[0])/(2*h)
        right = (a[1]-b[1])/(2*step)
        yield dict(nu=nu, mu=c[0], X=c[1], margin=c[2], dnu=step, du=h, dmu_du=left, dX_dnu=right,
                   discrepancy=left-right, min_margin=min([c[2]]+[v[2] for v in vals]),
                   max_ds=max([c[3]]+[v[3] for v in vals]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", choices=[CONTROL, "rai"], default=CONTROL)
    ap.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--length", type=int, default=6)
    ap.add_argument("--gamma", type=float, default=0.)
    ap.add_argument("--convention", choices=["bare", "local"], default="bare")
    ap.add_argument("--beta", type=float, default=1/(11.6*KB))
    ap.add_argument("--targets", type=float, nargs="+", default=[0., .2, .4, .6, .9, 1.2, 1.6, 1.8, 2.3, 2.8, 3.3])
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    p, lat, source = configuration(a.model, a.length, a.qmc)
    prepare(a.out, source_hashes=source, **{k: v for k, v in vars(a).items() if k not in ("out", "qmc")})
    exact = [exact_control(p.u, m, a.beta, h) for m in (30., 78.) for h in (.1, .05, .025, .0125)]
    write_csv(a.out / "exact.csv", exact)
    rows, failures = [], []
    for nu in a.targets:
        try:
            trial = list(stencil(p, lat, a.beta, a.size, a.gamma, a.convention, nu, a.reverse))
        except (ArithmeticError, RuntimeError, ValueError) as e:
            failures.append({"nu": nu, "error": str(e)})
            continue
        rows.extend(trial)
        print(nu, *(round(trial[-1][k], 7) for k in ["margin", "dmu_du", "dX_dnu", "discrepancy"]),
              "previous", round(trial[-2]["discrepancy"], 7), flush=True)
    if rows:
        write_csv(a.out / "maxwell.csv", rows)
    json_dump(a.out / "failures.json", failures)


if __name__ == "__main__":
    main()
