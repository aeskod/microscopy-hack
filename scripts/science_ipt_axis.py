"""Independent constrained-filling Matsubara runs. No reference spectra used by default."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from cascade_science.thf_reference import Lattice, Model, Problem, State, rai_matrices
from science_ipt_runs import CONTROL, SECOND, KB, data_path, digest, json_dump, prepare
from science_ipt_weights import write_csv

QMC_HASHES = {
    "Fig5.zip": "1d8ff5441eff3a5a48100df0ebc7fdbb33463262dac2196dabbf0a993629b9b2",
    "Fig7.zip": "e55ae4770d80f6da439bd0ca4675781262d4d270d9fdcc40558601897a117e81",
    "w2dynamics_input_files.zip": "4a3052a03e1865bddc155da3855a604fbe5033c4300aca717e821a0546a2bb20",
}


def verified(reference, name):
    path = reference / name
    if digest(path) != QMC_HASHES[name]:
        raise ValueError(f"Unexpected contents of {name}, check Zenodo 13378388")
    return path


def configuration(model, length, reference):
    if model == "rai":
        p = Model()
        source = {}
    else:
        path = data_path() / "theory/ipt" / (model + ".npz")
        if path.name != model+".npz" or not path.is_file():
            raise ValueError("Choose a released model stem")
        with np.load(path, allow_pickle=False) as z:
            p = Model.from_params(json.loads(str(z["params_json"]))["thf"])
        source = {path.name: digest(path)}
    if length:
        lat = Lattice.build(p, length)
    elif model == "rai":
        path = verified(reference, "w2dynamics_input_files.zip")
        lat = Lattice(*rai_matrices(path))
        source[path.name] = digest(path)
    else:
        raise ValueError("Choose a positive mesh length, or length 0 for the Rai input matrices")
    return p, lat, source


def interaction(p, cfg):
    """The thermodynamic contour changes only the local interaction at fixed H0, V and W."""
    if "override_u" in cfg:
        u = cfg["override_u"]
        if not np.isfinite(u) or u <= 0:
            raise ValueError("Invalid interaction on thermodynamic contour")
        p = replace(p, u=u)
    if cfg["parameters"] != asdict(p):
        raise ValueError("Impurity parameters differ from the declared model")
    return p


def run(out, q, targets, tol, mix, depth, maxit, start):
    seed, rows, failures, trials = None, [], [], []
    for nu in targets:
        label = f"{nu:+.4f}"
        if start != "continue":
            seed = None
        if start == "zero" or start == "weak":
            initial = 0 if start == "zero" else (.25*q.model.u)**2
            seed = State(nu, 0., 0., initial / q.grid.z)
        attempts = [(seed, mix, depth)]
        if start == "continue":
            attempts.extend([(None, .1, depth), (None, .05, 0)])
        for j, (initial, alpha, history) in enumerate(attempts):
            origin = "atom pole" if initial is None else ("previous" if start == "continue" else start)
            job = dict(nu=nu, start=origin, mix=alpha, depth=history)
            try:
                state, row, hist = q.solve(nu, initial, mix=alpha, depth=history, tol=tol, maxit=maxit)
            except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as e:
                trials.append(dict(job, error=str(e)))
                continue
            row.update(attempt=j, start=origin)
            trials.append(dict(job, result=row))
            path = out / (f"nu_{label}.npz" if row["converged"] else f"miss_{label}_{j}.npz")
            np.savez_compressed(path, z=q.grid.z, sigma=state.sigma, vf=state.vf,
                                mu_c=state.mu_c, mt=state.mt,
                                history=np.array([[r[x] for x in ("mu", "nf", "pair", "ds", "dvf")]
                                                  for r in hist]))
            if row["converged"]:
                rows.append(row)
                seed = State(state.vf, row["mu_c"], row["mt"], state.sigma)
                print(label, row["iterations"], *[round(row[x], 8) for x in
                      ("mu", "mu_c", "nf", "margin", "ds")], flush=True)
                break
        else:
            print(label, "FAILED", flush=True)
            seed = None
            failures.append(nu)
    if rows:
        write_csv(out / "axis.csv", rows)
    json_dump(out / "attempts.json", dict(trials=trials, failed=failures))
    print(f"{len(rows)}/{len(targets)} converged. Failed:", failures)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--model", default=CONTROL, help="Released map stem or rai")
    p.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    p.add_argument("--length", type=int, default=6, help="0 = actual Rai W2dynamics matrices")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--gamma", type=float, default=1.)
    p.add_argument("--beta", type=float, default=1 / (KB * 11.6))
    p.add_argument("--convention", choices=["bare", "local"], default="bare")
    p.add_argument("--start", choices=["continue", "pole", "zero", "weak"], default="continue")
    p.add_argument("--targets", nargs="+", type=float, default=(np.arange(39) / 10).tolist())
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--mix", type=float, default=.25)
    p.add_argument("--maxit", type=int, default=350)
    p.add_argument("--tol", type=float, default=1e-7)
    p.add_argument("--depth", type=int, default=5)
    a = p.parse_args()
    if a.reverse:
        a.targets.reverse()
    if len(set(round(x, 4) for x in a.targets)) != len(a.targets) or any(abs(x) > 4 for x in a.targets):
        p.error("Use distinct targets in [-4, 4]")
    model, lat, hashes = configuration(a.model, a.length, a.qmc)
    prepare(a.out, parameters=asdict(model), source_sha256=hashes, nodes=len(lat.h), rng=None,
            **{k: v for k, v in vars(a).items() if k not in ["out", "qmc"]})
    problem = Problem(model, lat, a.beta, a.size, a.gamma, a.convention)
    run(a.out, problem, a.targets, a.tol, a.mix, a.depth, a.maxit, a.start)


if __name__ == "__main__":
    main()
