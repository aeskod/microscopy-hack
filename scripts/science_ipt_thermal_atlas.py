"""Paired, continuous-hexagon IPT temperature changes around the first charging step."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from cascade_science.radial import Hexagon
from cascade_science.thf_reference import Model, Problem, State
from science_ipt_runs import KB, data_path, digest, json_dump, prepare
from science_ipt_weights import write_csv


TEMPS = (11.40675, 40.75045)
TARGETS = np.arange(11)/10


def sweep(p, lattice, size, gamma, temp, reverse):
    grid = Problem(p, lattice, 1/(KB*temp), size, gamma)
    rows, sigma, missing, seed = {}, [], [], None
    for nu in (TARGETS[::-1] if reverse else TARGETS):
        trials = []
        for i, (init, mix, depth) in enumerate(((seed, .25, 5), (None, .1, 5), (None, .05, 0))):
            try:
                state, r, _ = grid.solve(nu, init, mix=mix, depth=depth, maxit=450, tol=1.e-8)
                if not r["converged"]:
                    trials.append(dict(ds=r["ds"], dvf=r["dvf"]))
                    continue
                test = State(state.vf, r["mu_c"], r["mt"], state.sigma)
                _, again = grid.step(nu, test)
                if max(again["ds"], 40*again["dvf"]) > 5.e-8 or abs(again["charge_error"]) > 1.e-8:
                    trials.append(dict(recheck=again["ds"], dvf=again["dvf"]))
                    continue
            except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
                trials.append(dict(error=str(exc)))
                continue
            seed = test
            rows[nu] = dict(**r, temperature=temp, attempt=i, rechecked_ds=again["ds"],
                            rechecked_dvf=again["dvf"], rechecked_charge=again["charge_error"])
            sigma.append(state.sigma)
            break
        else:
            seed = None
        if trials:
            missing.append(dict(nu=nu, present=nu in rows, attempts=trials))
    return rows, sigma, missing


def one(job):
    f, order, gamma, size, reverse, folder = job
    with np.load(f, allow_pickle=False) as z:
        if float(z["T_K"]) != 11.6 or "mean field lmf" not in str(z["solver"]):
            raise ValueError("Expected a published control at 11.6 K")
        p = Model.from_params(json.loads(str(z["params_json"]))["thf"])
    lat = Hexagon(p, order)
    series, outcomes, archive = [], [], {}
    for j, t in enumerate(TEMPS):
        rows, sigma, failures = sweep(p, lat, size, gamma, t, reverse)
        archive["nu"+str(j)] = list(rows)
        archive["sigma"+str(j)] = sigma
        series.append(rows)
        outcomes.append(failures)
    starts, ends = series
    common = sorted(starts.keys() & ends.keys())
    pairs = []
    if 0. in common:
        for nu in common:
            lo, hi = starts[nu], ends[nu]
            def change(key):
                return (hi[key]-ends[0.][key])-(lo[key]-starts[0.][key])
            x0, x1 = 8*lo["nf"]-4, 8*hi["nf"]-4
            redistribution = -(2*p.w-p.v)*8*change("nf")
            pairs.append(dict(model=f.stem, gamma=gamma, nu=nu, theta=p.theta, u=p.u, w=p.w, v=p.v,
                              dmc=change("mu_c"), dmf=change("mu_f"), dmu=change("mu"),
                              static=redistribution, residual=change("mu_c")-change("mu_f")-redistribution,
                              x0=x0, x1=x1, mc0=lo["mu_c"], mc1=hi["mu_c"],
                              margin0=lo["margin"], margin1=hi["margin"]))
    path = folder/f"{f.stem}.npz"
    np.savez_compressed(path, **archive)
    rows = [dict(model=f.stem, gamma=gamma, **r) for a in series for r in a.values()]
    return dict(model=f.stem, parameters=asdict(p), trials=outcomes, sha256=digest(path)), rows, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--gamma", type=float, default=1.)
    ap.add_argument("--order", type=int, default=120)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    files = sorted((data_path()/"theory/ipt").glob("*.npz"))
    if (len(files) != 86 or not 1 <= a.workers <= 16 or not 0 <= a.gamma <= 50
            or not 32 <= a.order <= 2048 or not 128 <= a.size <= 8192):
        ap.error("Check model count, resolution, worker count or linewidth")
    prepare(a.out, inputs={f.name: digest(f) for f in files}, seed=None, gamma=a.gamma,
            temperatures=TEMPS, targets=TARGETS.tolist(), size=a.size, order=a.order, workers=a.workers,
            reverse=a.reverse, control="fixed nominal charge, continuous hexagon")
    jobs = [(f, a.order, a.gamma, a.size, a.reverse, a.out) for f in files]
    status, steps, changes = [], [], []
    with ProcessPoolExecutor(a.workers) as pool:
        for record, rows, pairs in pool.map(one, jobs):
            print(record["model"], len(rows), len(pairs), flush=True)
            status.append(record)
            steps.extend(rows)
            changes.extend(pairs)
    json_dump(a.out/"outcomes.json", status)
    write_csv(a.out/"steps.csv", steps)
    write_csv(a.out/"changes.csv", changes)
    center = [v["dmc"] for v in changes if v["nu"] == .7]
    if center:
        print(a.gamma, len(steps), len(changes), len(center), np.quantile(center, [0, .5, 1]),
              "negative", sum(x < 0 for x in center), flush=True)


if __name__ == "__main__":
    main()
