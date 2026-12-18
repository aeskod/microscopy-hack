"""Carry all distinct recovered and swept states through successively finer Matsubara/k grids."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from cascade_science.rational_bounds import integers
from cascade_science.thf_reference import Problem, State, Lattice
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_rational import classify
from science_ipt_recover import fixed
from science_ipt_runs import KB, digest, json_dump, prepare
from science_ipt_weights import write_csv

LEVELS = [(512, 6), (1024, 6), (1024, 12), (1024, 24)]
BETA = 1/(KB*11.6)
SOURCES = ("atlas_forward", "atlas_reverse")


def solve(q, nu, state, mass):
    if q.grid.size > len(state.sigma):
        tail = mass/q.grid.z[len(state.sigma):]
        state = State(state.vf, state.mu_c, state.mt, np.r_[state.sigma, tail])
    try:
        st, row, _ = q.solve(nu, state, maxit=50, tol=8.e-8)
        if row["converged"]:
            return st, "iterate", row["iterations"]
    except (ArithmeticError, ValueError, RuntimeError):
        pass
    st, report = fixed(q, nu, state)
    return st, "newton", report["calls"]


def evaluate(q, nu, state):
    p = q.model
    _, row = q.step(nu, state)
    if (max(row["ds"], 40*row["dvf"]) > 3e-7 or row["charge_error"] > 1e-8
            or np.max(state.sigma.imag) > 0 or not np.isfinite(list(row.values())).all()):
        raise ArithmeticError("Invalid posterior residual")
    z, s = q.grid.z[:256], state.sigma[:256]
    mf, mc = row["mu_f"], row["mu_c"]
    g = q.lattice.green(z+mf-7*p.u*state.vf/8-s, z+mc+1j*q.broadening)[0]
    if (abs(g[0]-complex(row["gf0_re"], row["gf0_im"])) > 1e-11 or q.lattice.variance > 10000
            or abs(p.gamma) > 44 or abs(p.prime) > 2000 or not 0 < p.theta <= 1.2):
        raise ArithmeticError("Incorrect Hamiltonian or variance bound")
    stats = dict(beta=str(Fraction(float(q.grid.beta))), u=str(Fraction(float(p.u))),
                 mu_f=str(Fraction(float(mf))), **integers(g, s))
    reason, gap = classify(stats)
    return row, dict(stats, reason=reason, upper_e14=gap), g


def seeds(root, name, rows, recovered):
    states = defaultdict(list)
    for series in SOURCES:
        with np.load(root/series/(name+".npz"), allow_pickle=False) as z:
            for x, s in zip(z["nu"], z["sigma"], strict=True):
                r = rows[series, x]
                state = State(x-float(r["shift"])/r["w"], float(r["mu_c"]), float(r["mt"]), s)
                states[x].append((series, state, r))
    for r in recovered:
        with np.load(root/"recover"/r["file"], allow_pickle=False) as z:
            state = State(float(z["vf"]), float(z["mu_c"]), float(z["mt"]), z["sigma"])
            states[float(r["target"])].append((r["series"]+"/"+r["file"], state, r))
    for nu, starts in sorted(states.items()):
        distinct = []
        for tag, state, row in starts:
            mu = float(row["mu"])
            if any(abs(m-mu) < .001 and max(abs(s-state.sigma)) < .001 for m, s in distinct):
                continue
            distinct.append((mu, state.sigma))
            yield nu, len(distinct)-1, tag, state, row


def series(job):
    root, out, name, original, recovered, params, hashes, levels, test = job
    p, lat, checked = configuration(name, 6, root/"qmc")
    if asdict(p) != params or any(hashes[k] != v for k, v in checked.items()):
        raise ValueError("Mismatched material parameters")
    for r in original.values():
        r["w"] = p.w
    lattices = {6: lat}
    problems = []
    for size, length in levels:
        if length not in lattices:
            lattices[length] = Lattice.build(p, length)
        problems.append(Problem(p, lattices[length], BETA, size))
    records, proofs, failed = [], [], []
    data = [[] for q in problems]
    for nu, j, origin, state, source in seeds(root, name, original, recovered):
        if test and nu not in test:
            continue
        for i, (q, (size, length)) in enumerate(zip(problems, levels, strict=True)):
            key = dict(model=name, nu=nu, start=j, src=origin, level=i, freq=size, length=length)
            method, count = "replay", 1
            try:
                if i:
                    state, method, count = solve(q, nu, state, last["moment"])
                row, proof, g = evaluate(q, nu, state)
            except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as e:
                failed.append(dict(**key, error=str(e)))
                break
            if not i and abs(row["mu"]-float(source["mu"])) > 1e-6:
                raise ArithmeticError("Original root does not reproduce")
            change = dict(delta_mu=0., delta_g=0., delta_sigma=0., delta_mf=0., delta_margin=0.)
            if i:
                change = dict(delta_mu=row["mu"]-last["mu"], delta_g=max(abs(g-g_prev)),
                              delta_sigma=max(abs(state.sigma[:256]-s_prev)),
                              delta_mf=row["mu_f"]-last["mu_f"], delta_margin=row["margin"]-last["margin"])
            last, g_prev, s_prev = row, g, state.sigma[:256]
            pos = len(data[i])
            records.append(dict(**key, method=method, calls=count, index=pos, excluded=bool(proof["reason"]),
                                **change, **{k: v for k, v in row.items() if k != "nu"}))
            proofs.append(dict(series=f"nested_{i}_{j}", model=name, nu=nu, **proof))
            data[i].append(state.sigma)
            state = State(state.vf, row["mu_c"], row["mt"], state.sigma)
    if not records:
        raise ValueError(f"No solution for {name}")
    folder = out/name
    folder.mkdir()
    np.savez_compressed(folder/"states.npz", **{str(i): np.array(s) for i, s in enumerate(data)})
    write_csv(folder/"steps.csv", records)
    write_csv(folder/"witnesses.csv", proofs)
    json_dump(folder/"failures.json", failed)
    return records, proofs, failed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--targets", nargs="+", type=float)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--levels", type=int, default=4, choices=range(1, 5))
    a = ap.parse_args()
    levels = LEVELS[:a.levels]
    status = json.loads((a.root/SOURCES[0]/"status.json").read_text())
    hashes = json.loads((a.root/SOURCES[0]/"run.json").read_text())["settings"]["source_hashes"]
    names = a.models or sorted(status)
    if len(set(names)) != len(names) or set(names)-status.keys():
        ap.error("Use unique names in the original atlas")
    records, extras, inputs = defaultdict(dict), defaultdict(list), {}
    for series_name in SOURCES:
        table = a.root/series_name/"atlas.csv"
        inputs[str(table)] = digest(table)
        for r in read(table):
            records[r["model"]][series_name, float(r["nu"])] = r
        for name in names:
            file = table.parent/(name+".npz")
            inputs[str(file)] = digest(file)
    table = a.root/"recover/solutions.csv"
    inputs[str(table)] = digest(table)
    for r in read(table):
        if r["series"] in SOURCES:
            extras[r["model"]].append(r)
            path = table.parent/r["file"]
            inputs[str(path)] = digest(path)
    prepare(a.out, levels=levels, workers=a.workers, targets=a.targets, hashes=inputs,
            source_hashes=hashes, merge_tol=.001, rng=None)
    jobs = [(a.root, a.out, name, records[name], extras[name], status[name]["parameters"],
             hashes, levels, a.targets) for name in names]
    table, proofs, failed = [], [], []
    with ProcessPoolExecutor(a.workers) as pool:
        for name, (rows, witnesses, errors) in zip(names, pool.map(series, jobs), strict=True):
            table.extend(rows)
            proofs.extend(witnesses)
            failed.extend(errors)
            print(name, len(rows), len(errors), [sum(r["level"] == i and r["excluded"] for r in rows)
                                                for i in range(len(levels))], flush=True)
    write_csv(a.out/"steps.csv", table)
    write_csv(a.out/"witnesses.csv", proofs)
    json_dump(a.out/"failures.json", failed)


if __name__ == "__main__":
    main()
