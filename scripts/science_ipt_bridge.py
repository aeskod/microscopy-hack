"""Revisit failed k changes by gradually changing quadrature weights at fixed filling."""
import argparse
import json
from pathlib import Path

import numpy as np

from cascade_science.thf_reference import Lattice, Problem, State
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_nested import BETA, LEVELS, evaluate
from science_ipt_recover import fixed
from science_ipt_runs import digest, prepare, json_dump
from science_ipt_weights import write_csv


def blend(left, right, alpha):
    """Mixture of two normalized positive k quadratures, with no interpolation in frequency."""
    if not 0. <= alpha <= 1.:
        raise ValueError("Invalid mixture of k grids")
    if not alpha:
        return left
    if alpha == 1:
        return right
    return Lattice(np.concatenate((left.h, right.h)),
                   np.r_[(1-alpha)*left.weights, alpha*right.weights], reduce=False)


def change(p, start, old, new, size, nu):
    """Decrease increment on failure. A successful jump need not preserve the branch."""
    state, alpha, step = start, 0., .125
    history = []
    while alpha < 1. and len(history) < 90:
        x = min(1., alpha+step)
        q = Problem(p, blend(old, new, x), BETA, size)
        try:
            result, report = fixed(q, nu, state)
        except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            history.append(dict(alpha=x, status=str(exc)))
            step *= .5
            if step < 1./4096:
                break
        else:
            history.append(dict(alpha=x, status="ok", mu=report["mu"],
                                shift=float(max(abs(result.sigma-state.sigma))),
                                margin=report["margin"], calls=report["calls"]))
            alpha, state, step = x, result, min(.25, step*1.4)
    return (state if alpha == 1 else None), history


def retry(folder, name, nu, start, i, qmc):
    p, _, _ = configuration(name, 6, qmc)
    if i not in (2, 3):
        return [], [], [dict(error="Not a k change")], {}
    r, = [v for v in read(folder/"steps.csv") if float(v["nu"]) == nu
          and int(v["level"]) == i-1 and int(v["start"]) == start]
    with np.load(folder/"states.npz", allow_pickle=False) as f:
        state = State(nu-float(r["shift"])/p.w, float(r["mu_c"]), float(r["mt"]),
                      f[str(i-1)][int(r["index"])])
    size, length = LEVELS[i-1]
    old = Lattice.build(p, length)
    prev, _, g = evaluate(Problem(p, old, BETA, size), nu, state)
    if abs(prev["mu"]-float(r["mu"])) > 1.e-6:
        raise ArithmeticError("Source trajectory does not replay")
    desc = dict(model=name, nu=nu, start=start)
    rows, witnesses, tracks, states = [], [], [], {}
    for level in range(i, len(LEVELS)):
        x, k = LEVELS[level]
        new = Lattice.build(p, k)
        if x != size:
            raise ArithmeticError("Matsubara grid changed")
        advanced, log = change(p, state, old, new, size, nu)
        tracks.append(dict(**desc, level=level, history=log, completed=advanced is not None))
        if advanced is None:
            break
        row, proof, gnew = evaluate(Problem(p, new, BETA, size), nu, advanced)
        key = f"{name}_{nu:.1f}_{start}_{level}"
        states[key] = advanced.sigma
        shift = dict(delta_mu=row["mu"]-prev["mu"], delta_g=max(abs(gnew-g)),
                     delta_sigma=max(abs(advanced.sigma[:256]-state.sigma[:256])),
                     delta_mf=row["mu_f"]-prev["mu_f"], delta_margin=row["margin"]-prev["margin"])
        rows.append(dict(**desc, src=r["src"], level=level, freq=x, length=k, method="weighted",
                         calls=sum(z.get("calls", 0) for z in log), index=key,
                         excluded=bool(proof["reason"]), **shift, **{v: w for v, w in row.items() if v != "nu"}))
        witnesses.append(dict(series=f"nested_{level}_{start}", model=name, nu=nu, **proof))
        old, state, prev, g = new, advanced, row, gnew
    return rows, witnesses, tracks, states


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--models", nargs="+")
    a = ap.parse_args()
    folder = a.root/"nested"
    if a.models:
        if any(Path(k).name != k or not k.startswith("th") for k in a.models):
            ap.error("Choose model identifiers from the nested scan")
        fail = [t for name in a.models for t in json.loads((folder/name/"failures.json").read_text())]
    else:
        fail = json.loads((folder/"failures.json").read_text())
    source = json.loads((folder/"run.json").read_text())["settings"]["source_hashes"]
    files = [folder/k["model"]/f for k in fail for f in ("steps.csv", "states.npz", "failures.json")]
    prepare(a.out, inputs={str(f): digest(f) for f in files}, initial=.125, min_step=1./4096, rng=None)
    rows, proofs, tracks, states = [], [], [], {}
    for failure in fail:
        name = failure["model"]
        _, _, checked = configuration(name, 6, a.root/"qmc")
        if any(source[k] != v for k, v in checked.items()):
            raise ArithmeticError("Changed parameters")
        r, w, logs, data = retry(folder/name, name, failure["nu"], failure["start"],
                                 failure["level"], a.root/"qmc")
        rows.extend(r)
        tracks.extend(logs)
        proofs.extend(w)
        states.update(data)
        print(name, failure["nu"], failure["start"], [x.get("completed") for x in logs], flush=True)
    if rows:
        write_csv(a.out/"steps.csv", rows)
        write_csv(a.out/"witnesses.csv", proofs)
        np.savez_compressed(a.out/"states.npz", **states)
    json_dump(a.out/"history.json", tracks)


if __name__ == "__main__":
    main()
