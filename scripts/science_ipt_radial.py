"""Continue the nested atlas to a uniform continuous hexagon with angular integration."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from cascade_science.radial import Hexagon
from cascade_science.thf_reference import Lattice, Problem, State
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_nested import BETA, evaluate, solve
from science_ipt_runs import prepare, json_dump, digest
from science_ipt_weights import write_csv


def last_rows(folder):
    keys, last = set(), {}
    for r in read(folder/"steps.csv"):
        k, i = (float(r["nu"]), int(r["start"])), int(r["level"])
        if i == 0:
            if k in keys:
                raise ValueError("Repeated trajectory")
            keys.add(k)
        if k in last and int(last[k]["level"])+1 != i:
            raise ValueError("Missing trajectory")
        last[k] = r
    if keys != last.keys() or any(int(r["freq"]) != 1024 for r in last.values()):
        raise ValueError("Require 1024 Matsubara frequencies")
    return last


def green(q, nu, r, sigma):
    p = q.model
    vf = nu-float(r["shift"])/p.w
    z = q.grid.z[:256]
    return q.lattice.green(z+float(r["mu_f"])-7*p.u*vf/8-sigma[:256], z+float(r["mu_c"])+1j)[0]


def change(r, s, g, prev, s0, g0):
    return dict(delta_mu=r["mu"]-float(prev["mu"]), delta_mf=r["mu_f"]-float(prev["mu_f"]),
                delta_sigma=max(abs(s[:256]-s0[:256])), delta_g=max(abs(g-g0)),
                delta_margin=r["margin"]-float(prev["margin"]))


def advance(job):
    out, root, name, orders, check, targets = job
    p, _, _ = configuration(name, 6, root/"qmc")
    folder = root/"nested"/name
    last = last_rows(folder)
    rows, proofs, failures, checks = [], [], [], []
    saved, source = defaultdict(list), {}
    qs = [Problem(p, Hexagon(p, n), BETA, 1024) for n in orders]
    full = Problem(p, Hexagon(p, check, False), BETA, 1024)
    with np.load(folder/"states.npz", allow_pickle=False) as f:
        data = {i: f[i] for i in f if i != "0"}
    for (nu, j), original in sorted(last.items()):
        if targets and nu not in targets:
            continue
        length = int(original["length"])
        if length not in source:
            source[length] = Problem(p, Lattice.build(p, length), BETA, 1024)
        s = data[original["level"]][int(original["index"])]
        g = green(source[length], nu, original, s)
        if abs(g[0]-complex(float(original["gf0_re"]), float(original["gf0_im"]))) > 1.e-10:
            raise ArithmeticError("Source trajectory mismatch")
        state = State(nu-float(original["shift"])/p.w, float(original["mu_c"]), float(original["mt"]), s)
        prev, s0, g0 = original, s, g
        key = dict(model=name, nu=nu, start=j, length=length, src=original["src"])
        for q, order in zip(qs, orders, strict=True):
            try:
                nxt, how, calls = solve(q, nu, state, float(prev["moment"]))
                r, proof, g = evaluate(q, nu, nxt)
            except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                failures.append(dict(**key, order=order, error=str(e)))
                break
            rows.append(dict(**key, order=order, method=how, calls=calls, index=len(saved[order]),
                        excluded=bool(proof["reason"]), **change(r, nxt.sigma, g, prev, s0, g0),
                        **{k: v for k, v in r.items() if k != "nu"}))
            proofs.append(dict(series=f"radial_{order}_{j}", model=name, nu=nu, **proof))
            saved[order].append(nxt.sigma)
            state = State(nxt.vf, r["mu_c"], r["mt"], nxt.sigma)
            prev, s0, g0 = r, state.sigma, g
        else:
            # No additional iterations. Does the refined quadrature accept this state?
            try:
                _, r = full.step(nu, state)
                g = green(full, nu, r, state.sigma)
                diff = change(r, state.sigma, g, prev, s0, g0)
                residual = max(r["ds"], 40*r["dvf"])
                ok = (residual <= 3.e-7 and r["charge_error"] <= 1.e-8
                      and np.isfinite(list(r.values())).all())
                checks.append(dict(**key, order=check, residual=residual, charge=r["charge_error"],
                                   ok=bool(ok), **diff))
            except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                failures.append(dict(**key, order=check, error=str(e)))
    dest = out/name
    dest.mkdir()
    np.savez_compressed(dest/"states.npz", **{str(i): np.array(s) for i, s in saved.items()})
    for table, records in [("steps", rows), ("witnesses", proofs), ("validate", checks)]:
        if records:
            write_csv(dest/f"{table}.csv", records)
    json_dump(dest/"failures.json", failures)
    return rows, proofs, failures, checks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--targets", nargs="+", type=float)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--orders", type=int, nargs="+", default=[128, 256])
    ap.add_argument("--check", type=int, default=512)
    a = ap.parse_args()
    orders = a.orders+[a.check]
    if min(orders) < 16 or sorted(set(orders)) != orders:
        ap.error("Require increasing orders >= 16")
    hashes = json.loads((a.root/"nested/run.json").read_text())["settings"]["source_hashes"]
    allowed = {f.stem for f in map(Path, hashes)}
    models = a.models or sorted(allowed)
    if len(set(models)) != len(models) or set(models)-allowed:
        ap.error("Use distinct models in the original study")
    inputs = {}
    for name in models:
        _, _, original = configuration(name, 6, a.root/"qmc")
        if any(hashes[k] != v for k, v in original.items()):
            raise ValueError("Changed model")
        for f in ("states.npz", "steps.csv"):
            src = a.root/"nested"/name/f
            inputs[str(src)] = digest(src)
    prepare(a.out, source_hashes=hashes, inputs=inputs, models=models, targets=a.targets,
            orders=a.orders, check=a.check, workers=a.workers, size=1024, beta=BETA, rng=None)
    jobs = [(a.out, a.root, name, a.orders, a.check, a.targets) for name in models]
    table, witnesses, failed, checks = [], [], [], []
    with ProcessPoolExecutor(a.workers) as pool:
        for name, (rows, proofs, err, valid) in zip(models, pool.map(advance, jobs), strict=True):
            table.extend(rows)
            witnesses.extend(proofs)
            failed.extend(err)
            checks.extend(valid)
            print(name, len(rows), len(err), sum(r["ok"] for r in valid), len(valid),
                  max((r["residual"] for r in valid), default=None), flush=True)
    for name, records in [("steps", table), ("witnesses", witnesses), ("validate", checks)]:
        if records:
            write_csv(a.out/f"{name}.csv", records)
    json_dump(a.out/"failures.json", failed)


if __name__ == "__main__":
    main()
