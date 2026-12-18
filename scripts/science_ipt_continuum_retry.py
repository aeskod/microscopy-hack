"""Repair coverage of the continuous-zone scan without claiming unseen branch identities."""
import argparse
import json
from pathlib import Path

import numpy as np

from cascade_science.radial import Hexagon
from cascade_science.thf_reference import State
from science_ipt_axis import configuration
from science_ipt_continuum import problem
from science_ipt_ctcheck import read
from science_ipt_nested import BETA, evaluate, solve
from science_ipt_radial import change
from science_ipt_recover import continue_to
from science_ipt_runs import prepare, digest, json_dump
from science_ipt_weights import write_csv


def seeds(folder, bridge, p, name, nu, j):
    with np.load(bridge/"states.npz", allow_pickle=False) as f:
        for r in read(bridge/"steps.csv"):
            if (r["model"] == name and float(r["nu"]) == nu and int(r["start"]) == j
                    and int(r["level"]) == 3):
                yield "bridge", nu, State(nu-float(r["shift"])/p.w, float(r["mu_c"]),
                                           float(r["mt"]), f[r["index"]])
    with np.load(folder/"states.npz", allow_pickle=False) as f:
        states = f["1024"]
    for r in read(folder/"steps.csv"):
        x = float(r["nu"])
        if int(r["size"]) != 1024 or abs(x-nu) > .100001:
            continue
        if x == nu:
            # An already successful start at the exact key is not a recovery.
            continue
        yield "neighbor_"+r["start"], x, State(float(r["vf"]), float(r["seed_mu"]),
                                                float(r["seed_mt"]), states[int(r["index"])])
    yield "pole", nu, None


def attempt(folder, bridge, p, name, nu, j, order, full):
    base, fine = Hexagon(p, order), Hexagon(p, full, False)
    sizes = (1024, 2048)
    grids = [(problem(p, base, n, True), problem(p, fine, n, True)) for n in sizes]
    log = []
    for k, (kind, x, source) in enumerate(seeds(folder, bridge, p, name, nu, j)):
        trial = dict(model=name, nu=nu, start=j, trial=k, origin=kind, from_nu=x)
        rows, proofs, states = [], [], {}
        try:
            q = grids[0][0]
            if source is None:
                state, info, _ = q.solve(nu, maxit=350, tol=8.e-8)
                method, calls = "pole", info["iterations"]
            elif x != nu:
                state, info = continue_to(q, x, nu, source)
                method, calls = "continue", info["calls"]
            else:
                state, method, calls = solve(q, nu, source, 0.)
            for i, (q, test) in enumerate(grids):
                n = q.grid.size
                if i:
                    state, method, calls = solve(q, nu, state, prev["moment"])
                small, _, gg = evaluate(q, nu, state)
                record, witness, g = evaluate(test, nu, state)
                diff = change(record, state.sigma, g, small, state.sigma, gg)
                drift = (change(record, state.sigma, g, prev, old, old_g) if i else
                         dict.fromkeys(diff, None))
                index = f"{name}_{nu:.1f}_{j}_{k}_{n}"
                states[index] = state.sigma
                rows.append(dict(**trial, size=n, method=method, calls=calls, index=index,
                                 excluded=bool(witness["reason"]), **drift, radial_g=diff["delta_g"],
                                 radial_margin=diff["delta_margin"], radial_mu=diff["delta_mu"],
                                 vf=state.vf, seed_mu=state.mu_c, seed_mt=state.mt,
                                 **{v: w for v, w in record.items() if v != "nu"}))
                proofs.append(dict(series=f"retry_{n}_{j}_{k}", model=name, nu=nu, **witness))
                prev, old, old_g = record, state.sigma, g
                state = State(state.vf, record["mu_c"], record["mt"], state.sigma)
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as e:
            log.append(dict(**trial, result=str(e)))
        else:
            log.append(dict(**trial, result="ok"))
            yield rows, proofs, states, log
            log = []
    yield [], [], {}, log


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    a = ap.parse_args()
    rad, src, bridge = (a.root/k for k in ("radial", "continuum", "bridge"))
    cfg = json.loads((src/"run.json").read_text())["settings"]
    fail = json.loads((rad/"failures.json").read_text())
    if (cfg["beta"] != BETA or cfg["sizes"] != [1024, 2048] or not fail
            or json.loads((src/"failures.json").read_text())):
        raise ValueError("Expected complete frequency continuation on successful angular trajectories")
    paths = [src/"run.json", rad/"failures.json", bridge/"steps.csv", bridge/"states.npz"]
    for v in fail:
        if v["model"] not in cfg["models"]:
            raise ValueError("Missing model")
        paths.extend(src/v["model"]/k for k in ["states.npz", "steps.csv"])
    prepare(a.out, rng=None, inputs={str(p): digest(p) for p in paths}, orders=cfg["orders"], sizes=cfg["sizes"])
    rows, proofs, states, history = [], [], {}, []
    for v in fail:
        name, nu, j = v["model"], v["nu"], v["start"]
        p = configuration(name, 6, a.root/"qmc")[0]
        count = 0
        for rr, pp, ss, logs in attempt(src/name, bridge, p, name, nu, j, *cfg["orders"]):
            rows.extend(rr)
            proofs.extend(pp)
            states.update(ss)
            history.extend(logs)
            count += bool(rr)
        print(name, nu, j, count, flush=True)
    json_dump(a.out/"history.json", history)
    if rows:
        write_csv(a.out/"steps.csv", rows)
        write_csv(a.out/"witnesses.csv", proofs)
        np.savez_compressed(a.out/"states.npz", **states)


if __name__ == "__main__":
    main()
