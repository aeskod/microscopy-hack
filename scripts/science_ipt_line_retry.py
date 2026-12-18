"""Repeat failed high-contour runs using only damped time evolution from a lower line."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from cascade_science.ipt_contour import Line
from cascade_science.ipt_contour_root import Edges, Equilibrium
from science_ipt_line import posterior, references, rules
from science_ipt_line_proof import parameters
from science_ipt_runs import KB, digest, json_dump, prepare
from science_ipt_weights import write_csv


def lift(q, original, target, src):
    """Transport a *starting point* by multiplying the thermal triple sum by exp(-dh*t)."""
    old, line = original.line, q.line
    if old.beta != line.beta or old.step != line.step or line.height <= old.height or old.width < line.width:
        raise ValueError("Incompatible lines or unstable continuation")
    x, s = src
    trial = original.evaluate(target, x, s, steps=1)
    if max(abs(trial.residual)) > 1.e-8 or trial.diag["ds"] > 1.e-7:
        raise ValueError("Lower line root does not reproduce")
    y, diag = trial.eq.kernel.time(trial.g0)
    grid = replace(old, height=line.height)
    t = grid.t
    data = grid.retarded(y[:len(t)]*np.exp(-(line.height-old.height)*t))
    active = abs(old.z.real) <= line.width
    np.testing.assert_array_equal(grid.z[active], line.z)
    eq = q.dynamic(target, x)
    s2 = data[active]
    return x, eq.mass*s2/(diag["q"]+eq.den*s2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("warm", type=Path)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--tol", type=float)
    a = ap.parse_args()
    opts, p, _, source = parameters(a.run)
    prev, _, table, low = parameters(a.warm)
    if (any(prev[k] != opts[k] for k in ("axis", "inputs", "temperature", "length", "material")) or
            not 0 <= a.depth <= 20):
        ap.error("Changed system or invalid mixing depth")
    _, _, _, refs, fields, bias = references(Path(opts["axis"]))
    tasks = json.loads((a.run/"failed.json").read_text())
    by_idx = {int(r["ref"]): r for r in table}
    if not tasks or any(r["ref"] not in by_idx for r in tasks):
        ap.error("Require a second root for every failed initial state")
    opts.update(initial="lift", sources=source | low, retry=str(a.run), anchor=str(a.warm),
                perturbation=[0.]*4, targets=sorted(set(r["nu"] for r in tasks)))
    opts["controls"]["depth"] = a.depth
    if a.tol is not None:
        if not 0 < a.tol <= opts["controls"]["tol"]:
            ap.error("May only tighten the inner tolerance")
        opts["controls"]["tol"] = a.tol
    prepare(a.out, **opts)

    line = Line(**opts["contour"])
    lat, check = rules(p, opts["length"], opts["radial"])
    q = Equilibrium(line, lat, p, order=opts["tail"], edge=opts["edge"])
    if opts["radial"] == prev["radial"]:
        seed_lat = lat
    else:
        seed_lat = rules(p, prev["length"], prev["radial"])[0]
    seed = Equilibrium(Line(**prev["contour"]), seed_lat, p, order=prev["tail"], edge=prev["edge"])
    other = Edges(line, 12 if opts["tail"] == 10 else 10, .75)
    kernel = line.response(bias, beta=1/(KB*6.))
    accepted, failed, histories = [], [], []
    for r in tasks:
        keys = {k: r[k] for k in ("nu", "start", "ref", "excluded")}
        nu, idx = r["nu"], r["ref"]
        entry = by_idx[idx]
        if float(entry["nu"]) != nu or int(entry["start"]) != keys["start"]:
            raise ArithmeticError("Unpaired branch")
        with np.load(a.warm/entry["file"], allow_pickle=False) as f:
            x, s = lift(q, seed, nu, (f["x"], f["sigma"]))
        try:
            ans, log, _ = q.solve(nu, x, s, **opts["controls"])
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            failed.append(dict(keys, reason=str(exc)))
            print(nu, idx, "failed", str(exc), flush=True)
            continue
        check_row, array = posterior(ans, q, check, kernel, bias, refs[idx], fields[idx], other)
        row = dict(keys, steps=len(log), inner=sum(it["iterations"] for it in log),
                   max_static=max(abs(ans.residual)), **ans.record(), **check_row)
        if not np.isfinite([float(v) for k, v in row.items() if k != "excluded"]).all():
            raise ArithmeticError("Non-finite posterior")
        file = a.out/f"root{idx:03d}.npz"
        np.savez_compressed(file, bias=bias, residual=ans.residual, **array)
        ok = bool(row["excess"] < 0 and row["min_signal"] >= -1.e-11 and row["kdiff"] < 1.e-8
                  and row["posterior_ds"] < 1.e-6 and row["posterior_static"] < 1.e-7
                  and row["delta_g"] < 1.e-7 and row["delta_sigma"] < 1.e-4 and abs(row["delta_mu"]) < 1.e-5)
        accepted.append(dict(row, passed=ok, file=file.name, sha256=digest(file)))
        histories.extend(dict(keys, probe=i, **entry) for i, entry in enumerate(log))
        print(nu, idx, ok, row["inner"], *[f"{row[k]:.4g}" for k in
              ("delta_mu", "delta_sigma", "delta_g", "posterior_ds", "edge_sg", "kdiff")], flush=True)
    json_dump(a.out/"failed.json", failed)
    if accepted:
        write_csv(a.out/"roots.csv", accepted)
        write_csv(a.out/"iterations.csv", histories)
    print(len(accepted), sum(x["passed"] for x in accepted), len(failed), flush=True)
    if failed or any(not r["passed"] for r in accepted):
        raise ArithmeticError("Not all missing roots verified")


if __name__ == "__main__":
    main()
