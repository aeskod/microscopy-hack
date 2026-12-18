"""Predict and measure the feedback of the hexagonal mesh on converged Matsubara IPT."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.linalg import lu_factor

from cascade_science.hexagon_rules import lattice
from cascade_science.ipt_response import Differential, Equation, Perturbation, pack, refine
from cascade_science.radial import Hexagon
from cascade_science.spline_integral import SplineGrid
from cascade_science.thf_reference import Problem, State
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_nested import BETA
from science_ipt_runs import CANDIDATE, CONTROL, digest, json_dump, prepare
from science_ipt_weights import write_csv

LEVELS = (6, 12, 24, 48, 96)
RULES = ("vertices", "outer4", "outer8")
OBS = ("mu", "n", "pair", "midpoint")
PREREG = {CONTROL: None, CANDIDATE: (.1, .3, .7, 1.8)}
CACHE = {}


def setup(name, size, length=0, method=None):
    key = name, size, length, method
    if key not in CACHE:
        p = configuration(name, 6, Path("outputs/qmc"))[0]
        lat = lattice(p, length, method) if length else Hexagon(p, 320)
        q = Problem(p, lat, BETA, size)
        q.grid = SplineGrid(BETA, size)
        CACHE[key] = q
    return CACHE[key]


def table(v, prefix=""):
    return {prefix+k: x for k, x in zip(OBS, v, strict=True)}


def check(eq):
    _, r = eq.problem.step(eq.nu, eq.state)
    delta = np.max(abs(eq.observables()-[r[k] for k in ("mu", "nf", "pair", "midpoint")]))
    if (not np.isfinite(list(r.values())).all() or max(r["ds"], 40*r["dvf"], delta) >= 1.e-7
            or max(r["charge_error"], r["n0_error"]) >= 1.e-8):
        raise ArithmeticError("Independent nested solve did not reproduce fixed point")
    return dict(nested_d=max(r["ds"], 40*r["dvf"]), nested_obs=delta, charge=r["charge_error"])


def measure(job):
    root, out, row, size, lengths, shifted = job
    name, nu, j = row["model"], float(row["nu"]), int(row["start"])
    key = dict(model=name, nu=nu, start=j)
    folder = root/"continuum"/name
    with np.load(folder/"states.npz", allow_pickle=False) as z:
        sig = z["1024"][int(row["index"]), :size]
    st = State(float(row["vf"]), float(row["mu_c"]), float(row["mt"]), sig)
    initial = pack(st)
    q = setup(name, size)
    ref, diagnostics = refine(q, nu, initial)
    if np.max(abs(ref.x-initial)) > .1:
        raise ArithmeticError("Reference branch may have changed")
    differential = Differential(ref)
    jac = differential.matrix()
    fac = lu_factor(jac)
    v, coeff = differential.response(fac, extra=Perturbation.mesh(ref))
    x, slope = differential.response(fac, dnu=1.)
    alt = Differential(ref, 1.e-5)
    # Directional residual with independent derivative step and boundary order.
    v_err = np.max(abs(alt.apply(v, extra=Perturbation.mesh(ref, 128))[0]))
    x_err = np.max(abs(alt.apply(x, dnu=1.)[0]))
    base = dict(**key, **table(ref.observables()), **diagnostics, **check(ref),
                **table(coeff, "lead_"), **table(slope, "dnu_"),
                mesh_norm=max(abs(v)), nu_norm=max(abs(x)), mesh_check=v_err, nu_check=x_err)
    rows, errors = [], []
    states = {"ref": ref.x, "response": v, "tangent": x}
    launches = ref.x.copy()
    if shifted:
        # A visible displacement from the old state, including the dynamic part.
        launches[:3] += (.12, .25, -.375)
        launches[3:] *= 1.001
        full = Problem(q.model, Hexagon(q.model, 640, False), BETA, size)
        full.grid = q.grid
        replay = Equation(full, nu, ref.x)
        base.update(radial_residual=max(abs(replay.r)), radial_delta=max(abs(replay.r-ref.r)))
        states["initial"] = launches
    for length in lengths:
        for method in RULES:
            record = dict(**key, length=length, method=method)
            q1 = setup(name, size, length, method)
            try:
                eq, info = refine(q1, nu, launches, fac)
                verify = check(eq)
            except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as e:
                errors.append(dict(**record, error=str(e)))
                continue
            dr = eq.observables()-ref.observables()
            pred = coeff/length**2 if method == "vertices" else 0.
            rows.append(dict(**record, **info, **verify, **table(dr, "delta_"),
                             **table(dr-pred, "remain_"), delta_max=max(abs(eq.x-ref.x)),
                             delta_sigma=max(abs(eq.state.sigma-ref.state.sigma))))
            states[f"{length}_{method}"] = eq.x
    np.savez_compressed(out/f"{name}_{nu:.1f}_{j}.npz", **states)
    return base, rows, errors


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("out", type=Path)
    a.add_argument("--root", type=Path, default=Path("outputs"))
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--size", type=int, choices=(256, 512, 1024), default=512)
    a.add_argument("--lengths", type=int, nargs="+", default=LEVELS)
    a.add_argument("--models", nargs="+", choices=PREREG, default=list(PREREG))
    a.add_argument("--nu", nargs="+", type=float)
    a.add_argument("--shifted", action="store_true")
    args = a.parse_args()
    if (not 1 <= args.workers <= 4 or any(n < 6 or n > 192 for n in args.lengths)
            or sorted(set(args.lengths)) != list(args.lengths) or len(set(args.models)) != len(args.models)):
        a.error("Unsupported settings")
    inputs, jobs = {}, []
    for name in args.models:
        path = args.root/"continuum"/name
        inputs.update(configuration(name, 6, args.root/"qmc")[2])
        for src in (path/"steps.csv", path/"states.npz"):
            inputs[str(src)] = digest(src)
        use = args.nu or PREREG[name]
        targets = [r for r in read(path/"steps.csv") if int(r["size"]) == 1024 and
                   (use is None or float(r["nu"]) in use)]
        if not targets or use and set(use) != {float(r["nu"]) for r in targets}:
            a.error("No direct trajectory for some requested targets")
        jobs.extend((args.root, args.out, r, args.size, args.lengths, args.shifted) for r in targets)
    prepare(args.out, inputs=inputs, lengths=args.lengths, size=args.size, models=args.models,
            nu=args.nu, selection=PREREG, methods=RULES, beta=BETA, workers=args.workers, seed=None,
            shifted=args.shifted)
    ref, data, fails = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for base, rows, errors in pool.map(measure, jobs):
            print(base["model"], base["nu"], base["start"], len(rows), len(errors),
                  base["mesh_check"], base["nu_check"], flush=True)
            ref.append(base)
            data.extend(rows)
            fails.extend(errors)
    write_csv(args.out/"reference.csv", ref)
    if data:
        write_csv(args.out/"changes.csv", data)
    json_dump(args.out/"failures.json", fails)


if __name__ == "__main__":
    main()
