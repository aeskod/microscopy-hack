"""Backtrack missing mesh keys from the continuous-zone solutions, preserving provenance."""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np

from cascade_science.charge_moments import hybrid_cap, statistics
from cascade_science.radial import Hexagon
from cascade_science.thf_reference import Lattice, State
from science_ipt_axis import configuration
from science_ipt_continuum import problem
from science_ipt_ctcheck import read
from science_ipt_mesh_turn import sources
from science_ipt_nested import BETA, evaluate, solve
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_strength import decide
from science_ipt_weights import write_csv


def origin(root, name, nu, n):
    """Select one representative per saved root, preserving alternative source IDs."""
    seen = []
    for tag, path in (("direct", root/"continuum"/name), ("new", root/"continuum_retry")):
        with np.load(path/"states.npz", allow_pickle=False) as z:
            for r in read(path/"steps.csv"):
                if r["model"] != name or int(r["size"]) != n or float(r["nu"]) != nu:
                    continue
                s = z[r["index"]] if tag == "new" else z[str(n)][int(r["index"])]
                mu = float(r["mu"])
                label = tag+"_"+r["start"]+"_"+r.get("trial", "base")
                match = next((ls for val, old, _, ls in seen if abs(val-mu) < .001
                              and np.max(abs(s-old)) < .001), None)
                if match is not None:
                    match.append(label)
                else:
                    seen.append((mu, s, r, [label]))
    if not seen:
        raise ValueError("Missing continuous-zone solution")
    return seen


def compare(root, key, length, s, mu):
    name, nu = key
    paths = [(root/"nested"/name, False), (root/"bridge", True)]
    accepted = []
    for folder, extra in paths:
        with np.load(folder/"states.npz", allow_pickle=False) as z:
            for r in read(folder/"steps.csv"):
                if (r["model"] == name and float(r["nu"]) == nu and int(r["freq"]) == 1024
                        and int(r["length"]) == length):
                    saved = z[r["index"]] if extra else z[r["level"]][int(r["index"])]
                    err = np.max(abs(s[:1024]-saved))
                    accepted.append((max(abs(mu-float(r["mu"])), err), r["start"]))
    return len(accepted), min(accepted, default=(None, None))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--size", type=int, choices=(1024, 2048), default=1024)
    ap.add_argument("--lengths", type=int, nargs="+", default=[24, 12, 6])
    a = ap.parse_args()
    if any(not 1 <= n <= 96 for n in a.lengths) or a.lengths != sorted(set(a.lengths), reverse=True):
        ap.error("List unique lengths from 1 to 96 in descending order")
    root = a.root
    targets = sorted({(name, nu) for name, nu, _, _ in sources(root)})
    names = {name for name, _ in targets}
    folders = [root/"continuum_retry", root/"bridge"]
    folders += [root/k/name for name in names for k in ("nested", "continuum")]
    files = [f/k for f in folders for k in ("steps.csv", "states.npz")]
    files.extend([root/"bridge/history.json", root/"radial/failures.json"])
    prepare(a.out, size=a.size, lengths=a.lengths, targets=targets, rng=None,
            inputs={str(p): digest(p) for p in files})
    rows, stats, proof, vectors, fails = [], [], [], {}, []
    for name, nu in targets:
        p = configuration(name, 6, root/"qmc")[0]
        cap = hybrid_cap(p.theta, p.gamma, p.prime, p.lam)
        ref = problem(p, Hexagon(p, 640, False), a.size, True)
        for j, (mu, s, r, labels) in enumerate(origin(root, name, nu, a.size)):
            state = State(float(r["vf"]), float(r["seed_mu"]), float(r["seed_mt"]), s)
            prev, _, _ = evaluate(ref, nu, state)
            if abs(prev["mu"]-mu) > 1.e-8:
                raise ArithmeticError("Changed source")
            old = 0
            for length in a.lengths:
                base = problem(p, Lattice.build(p, length), a.size, True)
                info = dict(model=name, nu=nu, start=j, origin=",".join(labels), previous=old, length=length)
                try:
                    next_state, method, calls = solve(base, nu, state, prev["moment"])
                    out, _, _ = evaluate(base, nu, next_state)
                except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                    fails.append(dict(**info, message=str(e)))
                    continue
                dense = problem(p, Lattice.build(p, length, reduce=False), a.size, True)
                full, pair, _ = evaluate(dense, nu, next_state)
                if (abs(out["mu"]-full["mu"]) > 1.e-7 or abs(full["nf"]-out["nf"]) > 1.e-8
                        or abs(dense.lattice.variance-base.lattice.variance) > 1.e-8):
                    raise ArithmeticError("Inconsistent orbit reduction")
                key = f"{name}_{nu:.1f}_{j}_{length}"
                vectors[key] = next_state.sigma
                z = dense.grid.z[:512]
                g = dense.lattice.green(z+full["mu_f"]-7*p.u*next_state.vf/8-next_state.sigma[:512],
                                        z+full["mu_c"]+1j)[0]
                w = dict(model=name, nu=nu, level=length, start=j, trial=-1, source="reverse_mesh",
                         beta=str(Q(BETA)), u=str(Q(p.u)), mf=str(Q(full["mu_f"])), cap=cap,
                         data=statistics(g, next_state.sigma[:512]))
                stats.append(w)
                verdict = decide(w, "coarser")
                proof.append(verdict)
                n, (dist, nearest) = compare(root, (name, nu), length, next_state.sigma, full["mu"])
                rows.append(dict(info, **full, index=key, label=method, calls=calls, vf=next_state.vf,
                                 seed_mu=next_state.mu_c, seed_mt=next_state.mt, delta=full["mu"]-prev["mu"],
                                 d_sigma=max(abs(next_state.sigma-state.sigma)), old=n, closest=nearest,
                                 err=dist, excluded=verdict["excluded"], method=verdict["method"],
                                 pair_test=pair["reason"]))
                old, state, prev = length, next_state, full
            print(name, nu, j, old, len(fails), flush=True)
    write_csv(a.out/"steps.csv", rows)
    write_csv(a.out/"proof.csv", proof)
    json_dump(a.out/"failures.json", fails)
    with (a.out/"statistics.jsonl").open("x") as f:
        for r in stats:
            print(json.dumps(r, separators=(",", ":"), allow_nan=False), file=f)
    np.savez_compressed(a.out/"states.npz", **vectors)
    print(len(rows), len(fails), sum(r["excluded"] for r in rows))


if __name__ == "__main__":
    main()
