"""Replay both spline formulas and refine continuous-zone solutions in frequency."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from cascade_science.radial import Hexagon
from cascade_science.spline_integral import SplineGrid
from cascade_science.thf_reference import Problem, State
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_nested import BETA, evaluate, solve
from science_ipt_radial import change, green
from science_ipt_runs import digest, prepare, json_dump
from science_ipt_weights import write_csv


def problem(p, lat, size, stable):
    q = Problem(p, lat, BETA, size)
    if stable:
        q.grid = SplineGrid(BETA, size)
    return q


def compare(q0, q1, q2, q3, nu, state):
    base, steps = [], []
    results = {}
    for q, key in zip((q0, q1, q2, q3), ("old", "old_full", "new", "new_full"), strict=True):
        raw, r = q.step(nu, state)
        steps.append(raw.sigma)
        base.append(r)
        results[key] = max(r["ds"], 40*r["dvf"])
    if any(base[0][k] != base[2][k] or base[1][k] != base[3][k]
           for k in ("mu", "mu_c", "nf", "pair", "mt", "gf0_re", "gf0_im")):
        raise ArithmeticError("Spline experiment changed an input")
    results.update(old_change=max(abs(steps[0]-steps[1])), new_change=max(abs(steps[2]-steps[3])),
                   at_same_order=max(abs(steps[2]-steps[0])), full_order=max(abs(steps[3]-steps[1])),
                   peak=int(np.argmax(abs(steps[0]-steps[1]))))
    return results


def job(args):
    work, source, name, only, order, check, sizes = args
    p = configuration(name, 6, Path("outputs/qmc"))[0]
    folder = source/name
    records = [r for r in read(folder/"steps.csv") if int(r["order"]) == order]
    validation = {(r["nu"], r["start"]): r for r in read(folder/"validate.csv")}
    with np.load(folder/"states.npz") as f:
        sigma = f[str(order)]
    lat, full = Hexagon(p, order), Hexagon(p, check, False)
    coarse, fine = problem(p, lat, 1024, False), problem(p, full, 1024, False)
    levels = [(problem(p, lat, n, True), problem(p, full, n, True)) for n in sizes]
    rows, proofs, audit, failed = [], [], [], []
    saved = [[] for _ in sizes]
    for r in records:
        val = validation[r["nu"], r["start"]]
        if only and val["ok"] == "True":
            continue
        nu, j = float(r["nu"]), int(r["start"])
        sig = sigma[int(r["index"])]
        state = State(nu-float(r["shift"])/p.w, float(r["mu_c"]), float(r["mt"]), sig)
        k = dict(model=name, nu=nu, start=j, src=r["src"], length=int(r["length"]))
        diagnostics = compare(coarse, fine, *levels[0], nu, state)
        diagnostics.update(initial_ok=val["ok"] == "True", initial_residual=float(val["residual"]))
        audit.append(dict(**k, **diagnostics))
        g0 = green(coarse, nu, r, sig)
        prev = r
        for i, (q, test) in enumerate(levels):
            size = q.grid.size
            try:
                nxt, how, calls = solve(q, nu, state, float(prev["moment"]))
                small, _, gg = evaluate(q, nu, nxt)
                fullrow, proof, g = evaluate(test, nu, nxt)
            except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                failed.append(dict(**k, size=size, error=str(e)))
                break
            drift = change(fullrow, nxt.sigma, g, prev, state.sigma, g0)
            diff = change(fullrow, nxt.sigma, g, small, nxt.sigma, gg)
            saved[i].append(nxt.sigma)
            rows.append(dict(**k, size=size, index=len(saved[i])-1, method=how, calls=calls,
                             excluded=bool(proof["reason"]), **drift,
                             radial_g=diff["delta_g"], radial_mu=diff["delta_mu"],
                             radial_margin=diff["delta_margin"], vf=nxt.vf,
                             seed_mu=nxt.mu_c, seed_mt=nxt.mt,
                             **{k: v for k, v in fullrow.items() if k != "nu"}))
            proofs.append(dict(series=f"continuous_{size}_{j}", model=name, nu=nu, **proof))
            state = State(nxt.vf, fullrow["mu_c"], fullrow["mt"], nxt.sigma)
            prev, g0 = fullrow, g
    out = work/name
    out.mkdir()
    np.savez_compressed(out/"states.npz", **{str(n): np.array(x) for n, x in zip(sizes, saved, strict=True)})
    for filename, table in [("steps", rows), ("witnesses", proofs), ("transform", audit)]:
        if table:
            write_csv(out/f"{filename}.csv", table)
    json_dump(out/"failures.json", failed)
    return rows, proofs, audit, failed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", type=Path, default=Path("outputs/radial"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048])
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--only-failed", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((a.source/"run.json").read_text())["settings"]
    models = a.models or cfg["models"]
    if (sorted(set(a.sizes)) != a.sizes or a.sizes[0] != 1024 or len(set(models)) != len(models)
            or set(models)-set(cfg["models"]) or cfg["size"] != 1024 or cfg["beta"] != BETA):
        ap.error("Choose a valid subset of the source and increasing sizes from 1024")
    hashes = {}
    for name in models:
        for file in ("steps.csv", "states.npz", "validate.csv"):
            path = a.source/name/file
            hashes[str(path)] = digest(path)
        original = configuration(name, 6, Path("outputs/qmc"))[2]
        if any(v != cfg["source_hashes"][k] for k, v in original.items()):
            raise ValueError("Hamiltonian source changed")
    n, m = cfg["orders"][-1], cfg["check"]
    prepare(a.out, inputs=hashes, orders=[n, m], sizes=a.sizes, models=models, rng=None,
            only_failed=a.only_failed, workers=a.workers, beta=BETA)
    jobs = [(a.out, a.source, model, a.only_failed, n, m, a.sizes) for model in models]
    rows, proofs, comparison, failed = [], [], [], []
    with ProcessPoolExecutor(a.workers) as pool:
        for name, (r, p, x, f) in zip(models, pool.map(job, jobs), strict=True):
            rows.extend(r)
            proofs.extend(p)
            comparison.extend(x)
            failed.extend(f)
            print(name, len(x), len(r), len(f), max((y["new_change"] for y in x), default=0), flush=True)
    for file, entries in [("steps", rows), ("witnesses", proofs), ("transform", comparison)]:
        if entries:
            write_csv(a.out/(file+".csv"), entries)
    json_dump(a.out/"failures.json", failed)


if __name__ == "__main__":
    main()
