"""Independent continuation on all released model/target pairs, with a strict postcondition."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from cascade_science.thf_reference import Problem, Lattice, Model, State
from science_ipt_runs import KB, data_path, digest, prepare, json_dump
from science_ipt_weights import write_csv


def one(job):
    path, out, size, length, reverse = job
    with np.load(path, allow_pickle=False) as z:
        p = Model.from_params(json.loads(str(z["params_json"]))["thf"])
        w, mu, attained, n = (z[k] for k in ("w", "mu", "nu", "n_f"))
        beta = 1/(KB*float(z["T_K"]))
        sig0 = np.trapezoid((-z["sigma"].imag.astype(float)/np.pi)/(1j*np.pi/beta-w), w, axis=1)
        if "mean field lmf" not in str(z["solver"]) or float(z["T_K"]) != 11.6:
            raise ValueError("Wrong model")
    q = Problem(p, Lattice.build(p, length), beta, size)
    rows, bad, path_sigma = [], [], []
    seed = None
    for j in (reversed(range(len(mu))) if reverse else range(len(mu))):
        nu = float(round(attained[j], 1))
        for attempt, (start, mix, depth) in enumerate(((seed, .25, 5), (None, .1, 5), (None, .075, 0))):
            try:
                state, report, history = q.solve(nu, start, mix=mix, depth=depth, maxit=350, tol=1e-7)
            except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                bad.append(dict(nu=nu, attempt=attempt, error=str(e)))
                continue
            if not report["converged"]:
                bad.append(dict(nu=nu, attempt=attempt, ds=report["ds"], dvf=report["dvf"]))
                continue
            seed = State(state.vf, report["mu_c"], report["mt"], state.sigma)
            _, check = q.step(nu, seed)
            if max(check["ds"], 40*check["dvf"]) > 2.5e-7 or check["charge_error"] > 1e-8:
                bad.append(dict(nu=nu, attempt=attempt, ds=check["ds"], dvf=check["dvf"]))
                seed = None
                continue
            rows.append(dict(model=path.stem, u=p.u, theta=p.theta, **report, attempt=attempt,
                             replay_ds=check["ds"], replay_dvf=check["dvf"],
                             archive_mu=mu[j], archive_nf=n[j], archive_nu=attained[j],
                             abs_dsigma0=abs(state.sigma[0]-sig0[j])))
            path_sigma.append(state.sigma)
            break
        else:
            seed = None
    np.savez_compressed(out / (path.stem+".npz"), nu=[r["nu"] for r in rows], sigma=path_sigma, z=q.grid.z)
    return rows, dict(parameters=asdict(p), attempts=bad,
                      missing=sorted(set(np.round(attained, 1).tolist())-{r["nu"] for r in rows}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--length", type=int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reverse", action="store_true")
    a = parser.parse_args()
    files = sorted((data_path()/"theory/ipt").glob("*.npz"))
    if len(files) != 86:
        parser.error("Expected the full 86-map snapshot")
    prepare(a.out, source_hashes={f.name: digest(f) for f in files}, workers=a.workers,
            size=a.size, length=a.length, reverse=a.reverse, gamma=1., seed=None)
    jobs = [(f, a.out, a.size, a.length, a.reverse) for f in files]
    rows, results = [], {}
    with ProcessPoolExecutor(a.workers) as pool:
        for file, (entries, status) in zip(files, pool.map(one, jobs), strict=True):
            rows.extend(entries)
            results[file.stem] = status
            print(file.stem, len(entries), status["missing"], sum(r["margin"] < -1e-5 for r in entries),
                  flush=True)
    json_dump(a.out/"status.json", results)
    write_csv(a.out/"atlas.csv", rows)


if __name__ == "__main__":
    main()
