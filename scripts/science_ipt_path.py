"""Follow the entire equilibrium contour both ways and vary the deterministic grid."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from cascade_science.radial import Hexagon
from cascade_science.spline_integral import SplineGrid
from cascade_science.thf_reference import Lattice, Problem
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_cycle import BETA, shell, total
from science_ipt_maxwell import conjugate
from science_ipt_runs import CONTROL, digest, prepare
from science_ipt_weights import write_csv


def continuation(model, lat, size, n, convention, sign, ref, compare, stable=False, log=None, mix=.2):
    state, begin = None, None
    values, states = [], {}
    base = list(shell(n))
    for j in range(4*n+1):
        i = (j*sign) % (4*n)
        nu, du = base[i]
        problem = Problem(replace(model, u=model.u+du), lat, BETA, size, 0., convention)
        if stable:
            problem.grid = SplineGrid(BETA, size)
        state, rec, _ = problem.solve(nu, state, tol=5.e-9, mix=mix, maxit=450)
        _, row = problem.step(nu, state)
        if log is not None:
            with log.open("a") as handle:
                print(j, i, nu, du, rec["iterations"], row["ds"], 40*row["dvf"],
                      row["charge_error"], row["mu"], file=handle)
        if (not rec["converged"] or max(row["ds"], 40*row["dvf"]) > 2.e-8
                or row["charge_error"] > 1.e-8):
            raise ValueError(f"Unresolved path at j={j}, i={i}, nu={nu}, dU={du}, "
                             f"iterations={rec['iterations']}, ds={row['ds']}, dvf={row['dvf']}")
        if begin is None:
            begin = state
        if j == 4*n:
            cycle_shift = max(abs(state.sigma-begin.sigma))
            vf_shift = state.vf-begin.vf
            break
        ref_d = ref_s = ref_mu = None
        if compare:
            reference = ref/f"point_{i:03d}"
            saved, = read(reference/"axis.csv")
            if abs(nu-float(saved["nu"])) > 1e-12:
                raise ValueError("Mismatched ordered contour")
            with np.load(reference/f"nu_{nu:+.4f}.npz") as z:
                ref_s = max(abs(z["sigma"]-state.sigma))
                ref_d = abs(float(z["vf"])-state.vf)
            ref_mu = abs(float(saved["mu"])-row["mu"])
        states[i] = state.sigma.copy()
        values.append(dict(i=i, u=problem.model.u, **row, X=conjugate(row["nf"], row["pair"]),
                           ref_sigma=ref_s, ref_vf=ref_d, ref_mu=ref_mu))
    # Reorder by geometric node. The raw signed integral flips for the CW path.
    return sorted(values, key=lambda v: v["i"]), states, cycle_shift, vf_shift


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--reference", type=Path, default=Path("outputs/cycle/ipt"))
    ap.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    ap.add_argument("--stable", action="store_true")
    ap.add_argument("--radial", action="store_true", help="Add a continuous hexagon")
    ap.add_argument("--only", type=int, help="Run one k resolution, 0 for continuous")
    ap.add_argument("--back", action="store_true", help="Run only the negative direction")
    ap.add_argument("--convention", choices=["local", "bare"])
    ap.add_argument("--mix", default=.2, type=float)
    a = ap.parse_args()
    p, lat, hashes = configuration(CONTROL, 6, a.qmc)
    full = len(read(a.reference/"points.csv"))//4
    jobs = [(6, 512, full, "bare"), (6, 1024, 16, "bare"), (12, 1024, 16, "bare"),
            (24, 1024, 16, "bare"), (36, 1024, 16, "bare"), (6, 512, 16, "local")]
    if a.radial:
        jobs.append((0, 1024, 16, "bare"))
    if a.convention:
        jobs = [job for job in jobs if job[3] == a.convention]
    if a.only is not None:
        jobs = [job for job in jobs if job[0] == a.only]
        if not jobs:
            ap.error("Unknown resolution")
    prepare(a.out, qmc=hashes, ref=digest(a.reference/"points.csv"), jobs=jobs, beta=BETA, gamma=0., seed=None,
            stable=a.stable, back=a.back, order=320 if a.radial else None, mix=a.mix)
    results, nodes = [], []
    for length, size, count, convention in jobs:
        lattice = Hexagon(p, 320) if not length else (lat if length == 6 else Lattice.build(p, length))
        first = None
        for sign in ((-1,) if a.back else (1, -1)):
            compare = (length, size, count, convention) == (6, 512, full, "bare")
            rows, states, closure, vf = continuation(p, lattice, size, count, convention, sign,
                                     a.reference, compare, a.stable,
                                     a.out/f"path_{length}_{size}_{convention}_{sign}.log", a.mix)
            name = dict(length=length, size=size, convention=convention, sign=sign)
            if first is None:
                first = states
            diff = max(max(abs(v-first[i])) for i, v in states.items())
            for s in total(rows):
                results.append(dict(**name, **s, signed=sign*s["cycle"], closure=closure, closure_vf=vf,
                                    difference_forward=None if a.back else diff, max_ds=max(r["ds"] for r in rows),
                                    min_margin=min(r["margin"] for r in rows)))
            nodes.extend(dict(**name, **r) for r in rows)
            print(length, size, convention, sign, total(rows)[0]["cycle"], closure, diff,
                  min(r["margin"] for r in rows), flush=True)
    write_csv(a.out/"integrals.csv", results)
    write_csv(a.out/"nodes.csv", nodes)


if __name__ == "__main__":
    main()
