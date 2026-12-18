"""Exact binomial bath ensembles and weak-addition scaling, including equal-time checks."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cascade_science.bath_ensemble import Bath, binomial, exact, measures, one_level_quadrature, oracle_ipt
from cascade_science.ipt_reference import Matsubara, moment, pair_min
from science_ipt_runs import prepare
from science_ipt_weights import write_csv


CASES = {
    "two": Bath(2, 2., .39, (-.32, .65), (.21, .41)),
    "four": Bath(4, 2., -.87, (-.32, .65), (.21, .41)),
    "eight": Bath(8, 2., 1.36, (-.32, .65), (.21, .41)),
    "even": Bath(8, 2., 0., (-.47, .47), (.32, .32)),
    "resonant": Bath(8, 2., .75, (-.25, .75), (.4, .23)),
    "metal": Bath(8, 58.16, 0., (-.05, .05), (.015, .015)),
    "box": Bath(8, 58.16, 94/58.16, (-24/58.16, 21/58.16), ((10/58.16)**2, (12/58.16)**2)),
    "cold": Bath(8, 100., .4, (-.04, .075), (.011, .019)),
    "warm": Bath(8, .25, 1.36, (-.32, .65), (.21, .41)),
}


def layout(problem):
    return 1j*np.array([np.pi/problem.beta, 3*np.pi/problem.beta, 5*np.pi/problem.beta, .3, 1.])


def base(problem):
    z = layout(problem)
    ref = exact(problem, z)
    ipt = oracle_ipt(problem, z, ref.n, ref.pair)
    return z, ref, ipt


def study(problem, max_k):
    z, ref, ipt = base(problem)
    cache, rows = {}, []
    k = 1
    while k <= max_k:
        a = binomial(problem, z, k, cache)
        if k == 1:
            b = one_level_quadrature(problem, z)
            np.testing.assert_allclose(a.embedded, b.embedded, atol=5.e-12, rtol=5.e-12)
        rows.append(dict(k=k, energies=len(cache), **measures(problem, z, ref, a, ipt)))
        print("k", k, "G", rows[-1]["embedded_first"], "S", rows[-1]["sigma_first"],
              "density", rows[-1]["dn"], flush=True)
        k *= 2
    return rows


def scale(problem, powers):
    rows = []
    for p in powers:
        t = 2.**(-p)
        scaled = problem.group(problem.levels, [v*t for v in problem.weights])
        z, ref, ipt = base(scaled)
        result = one_level_quadrature(scaled, z)
        rows.append(dict(power=p, factor=t, mass=sum(scaled.weights), **measures(scaled, z, ref, result, ipt)))
    return rows


def traces(problem, sizes):
    tables = []
    for k in sizes:
        a = Matsubara(problem.beta, k)
        b = one_level_quadrature(problem, a.z)
        z, p = a.z, problem.flavors-1
        m = problem.mu
        for name, g in [("embedded", b.embedded), ("via_mean", 1/(z+m-problem.delta(z)-b.mean_sigma)),
                        ("plain", b.mean_g)]:
            n = a.occ(g)
            s = z+m-problem.delta(z)-1/g-p*(b.n-.5)
            pair = a.trace(s*g)/p+b.n*n
            c = moment(b.n, b.pair, 1., p+1)
            tables.append(dict(size=k, method=name, thermal_n=b.n, pair=b.pair, green_n=n, trace_pair=pair,
                               trace_margin=pair-pair_min(n, p+1), thermal_margin=b.pair-pair_min(b.n, p+1),
                               dn=n-b.n, dpair=pair-b.pair, c=c, loss=b.loss,
                               observed_mass=-s[-1].imag*z[-1].imag, max_imag=max(s.imag)))
    return tables


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--max-power", type=int, default=14)
    ap.add_argument("--sizes", nargs="+", type=int, default=[512, 1024, 2048])
    a = ap.parse_args()
    if (len(a.cases) != len(set(a.cases)) or not 1 <= a.steps <= 1024 or a.steps & (a.steps-1)
            or not 0 <= a.max_power <= 19 or a.sizes != sorted(set(a.sizes))
            or not 64 <= min(a.sizes) <= max(a.sizes) <= 8192):
        ap.error("Select distinct cases, a dyadic size, and increasing thermal cutoffs")
    prepare(a.out, cases={k: asdict(CASES[k]) for k in a.cases}, max_k=a.steps, max_power=a.max_power,
            thermal=a.sizes, seed=None, units="U", sampling="exact binomial enumeration")
    totals = {"scale": [], "traces": [], "average": []}
    for name in a.cases:
        q = CASES[name]
        print(name, "begin", flush=True)
        for tag, run, arg in [("scale", scale, range(a.max_power+1)), ("traces", traces, a.sizes),
                              ("average", study, a.steps)]:
            rows = [dict(case=name, **v) for v in run(q, arg)]
            if any(not np.isfinite([v for v in r.values() if not isinstance(v, str)]).all() for r in rows):
                raise ArithmeticError("Non-finite table")
            write_csv(a.out/f"{name}_{tag}.csv", rows)
            totals[tag].extend(rows)
            print(name, tag, len(rows), flush=True)
    for k, rows in totals.items():
        write_csv(a.out/(k+".csv"), rows)
    print(*map(len, totals.values()), flush=True)


if __name__ == "__main__":
    main()
