"""Pseudo-arclength continuation of the unpinned IPT equations near a fold."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import root

from cascade_science.thf_reference import Problem, State
from science_ipt_axis import configuration
from science_ipt_runs import digest, prepare, json_dump
from science_ipt_weights import write_csv


def pack(nu, st):
    return np.r_[80*nu, 40*st.vf, st.sigma.real, st.sigma.imag]


def unpack(x, nearby):
    a, b = np.split(x[2:], 2)
    return x[0]/80, State(x[1]/40, nearby.mu_c, nearby.mt, a+1j*b)


def correct(problem, x, tangent, near):
    """Newton-Krylov update of an augmented system, entirely off the real axis."""
    def residual(point):
        nu, st = unpack(point, near)
        new, _ = problem.step(nu, st)
        y = pack(nu, new) - point
        y[0] = np.dot(point-x, tangent)
        return y
    opts = dict(fatol=1e-7, maxiter=20, jac_options=dict(rdiff=2e-7, inner_maxiter=14))
    fit = root(residual, x, method="krylov", options=opts)
    if not fit.success or abs(fit.fun).max() > 2e-7:
        raise ValueError("Continuation step failed")
    nu, state = unpack(fit.x, near)
    raw, row = problem.step(nu, state)
    if max(row["ds"], 40*row["dvf"]) > 2e-7 or state.sigma.imag.max() > 0:
        raise ValueError("Residual too large or acausal state")
    return fit.x, raw, dict(row, calls=fit.nfev)


def follow(problem, start, nu, sign, ds, count):
    x = pack(nu, start)
    direction = np.zeros_like(x)
    direction[0] = sign
    first = x + .08*direction
    y, near, r = correct(problem, first, direction, start)
    path = [dict(r, direction=sign, step=0)]
    points = [y]
    for it in range(1, count):
        tangent = (y-x) / np.linalg.norm(y-x)
        for factor in (1., .5, .25, .1, .05):
            try:
                z, new, r = correct(problem, y+ds*factor*tangent, tangent, near)
            except (ArithmeticError, ValueError, RuntimeError):
                continue
            if np.linalg.norm(z-y) < 2*ds*factor:
                break
        else:
            return path, points, "failed"
        path.append(dict(r, direction=sign, step=it))
        points.append(z)
        if it % 10 == 0:
            print(sign, it, *(round(r[k], 6) for k in ("nu", "mu", "margin")), flush=True)
        x, y, near = y, z, new
        if r["mu"] < 146. or r["mu"] > 168. or not 2.63 < r["nu"] < 3.02:
            return path, points, "outside"
    return path, points, "budget"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    ap.add_argument("--nu", type=float, default=2.9)
    ap.add_argument("--ds", type=float, default=1.)
    ap.add_argument("--count", type=int, default=160)
    a = ap.parse_args()
    settings = json.loads((a.source/"run.json").read_text())["settings"]
    curve = next(r for r in json.loads((a.source/"roots.json").read_text()) if r["nu"] == a.nu)
    if len(curve["roots"]) != 3 or a.ds <= 0:
        ap.error("Use three verified starting solutions and a positive arclength step")
    j = np.argsort([r["mu"] for r in curve["roots"]])[1]
    src = a.source / f"root_{a.nu:.4f}_{j}.npz"
    with np.load(src, allow_pickle=False) as state:
        start = State(float(state["vf"]), float(state["mu_c"]), float(state["mt"]), state["sigma"])
    p, lat, hashes = configuration(settings["model"], settings["length"], a.qmc)
    if hashes != settings["hashes"]:
        raise ValueError("Source changes")
    problem = Problem(p, lat, settings["beta"], settings["size"], settings["gamma"])
    prepare(a.out, settings=settings, initial=digest(src), nu=a.nu, ds=a.ds, count=a.count)
    high, a1, reason1 = follow(problem, start, a.nu, 1, a.ds, a.count)
    low, a2, reason2 = follow(problem, start, a.nu, -1, a.ds, a.count)
    path = high[::-1]+low
    vectors = a1[::-1]+a2
    write_csv(a.out/"folds.csv", path)
    np.savez_compressed(a.out/"states.npz", x=vectors)
    # Interpolate predictors at fixed nu, then solve the actual equations again.
    report = []
    for nu in (2.75, 2.76, 2.8, 2.85, 2.9, 2.91, 2.92, 2.93):
        for i, (left, right) in enumerate(zip(path, path[1:])):
            if (left["nu"]-nu)*(right["nu"]-nu) >= 0:
                continue
            f = (nu-left["nu"])/(right["nu"]-left["nu"])
            x = (1-f)*vectors[i]+f*vectors[i+1]
            t = np.zeros_like(x)
            t[0] = 1
            try:
                y, _, row = correct(problem, x, t, State(0., left["mu_c"], left["mt"], x))
            except (ArithmeticError, RuntimeError, ValueError) as e:
                report.append(dict(nu=nu, error=str(e)))
                continue
            report.append(row)
            np.savez_compressed(a.out / f"fixed_{len(report)}.npz", x=y)
    json_dump(a.out/"check.json", dict(positive=reason1, negative=reason2, records=report))


if __name__ == "__main__":
    main()
