"""Generate independent reference fields and first 256 complex frequencies for the contour test."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cascade_science.radial import Hexagon
from cascade_science.spline_integral import SplineGrid
from cascade_science.thf_reference import Problem, State
from science_ipt_axis import configuration
from science_ipt_benchmarks import GRID
from science_ipt_ctcheck import read
from science_ipt_nested import BETA, evaluate, solve
from science_ipt_recover import continue_to
from science_ipt_runs import CONTROL, KB, digest, json_dump, prepare
from science_ipt_weights import write_csv


def seeds(root, name, model, radial):
    folder = root/("continuum" if radial else "nested")/name
    key, value = ("size", "2048") if radial else ("level", "1")
    seeds = []
    with np.load(folder/"states.npz", allow_pickle=False) as z:
        sigma = z[value]
        for r in read(folder/"steps.csv"):
            if r[key] != value:
                continue
            nu, j = float(r["nu"]), int(r["start"])
            s = sigma[int(r["index"])]
            if (r["model"] != name or abs(s[0]-complex(float(r["sigma0_re"]), float(r["sigma0_im"]))) > 1.e-11
                    or float(r["ds"]) > 3.e-7):
                raise ArithmeticError("Incompatible input fields")
            vf = nu-float(r["shift"])/model.w
            st = State(vf, float(r["mu_c"]), float(r["mt"]), s)
            seeds.append((nu, j, st, float(r["moment"])))
    return seeds, {str(f): digest(f) for f in (folder/"steps.csv", folder/"states.npz")}


def problem(p, lattice, temp, size):
    q = Problem(p, lattice, 1/(KB*temp), size)
    q.grid = SplineGrid(q.grid.beta, size)
    return q


def transport(st, beta, mass, dest):
    z = dest.grid.z
    y = (np.arange(len(st.sigma))+.5)*(2*np.pi/beta)
    s = np.interp(z.imag, y, st.sigma)
    s[z.imag > y[-1]] = mass/z[z.imag > y[-1]]
    return State(st.vf, st.mu_c, st.mt, s)


def continuation(problems, nu, seed, mass):
    beta, state = BETA, seed
    count, modes = 0, []
    for q in problems:
        st = transport(state, beta, mass, q)
        state, how, calls = solve(q, nu, st, mass)
        _, r = q.step(nu, state)
        count += calls
        mass = r["moment"]
        state = State(state.vf, r["mu_c"], r["mt"], state.sigma)
        beta = q.grid.beta
        modes.append(how)
    return state, "/".join(modes), count


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--model", default=CONTROL)
    ap.add_argument("--radial", action="store_true")
    ap.add_argument("--temperature", type=float, choices=[6., 11.6], default=11.6)
    ap.add_argument("--order", type=int, default=160)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--targets", type=float, nargs="+", default=GRID.tolist())
    a = ap.parse_args()
    if (not 64 <= a.order <= 768 or not 1024 <= a.size <= 4096
            or not set(a.targets) <= set(GRID) or len(set(a.targets)) != len(a.targets)):
        ap.error("Invalid design")
    p, lat, hashes = configuration(a.model, 6, a.root/"qmc")
    initial, paths = seeds(a.root, a.model, p, a.radial)
    high = lat
    if a.radial:
        lat, high = Hexagon(p, a.order), Hexagon(p, 2*a.order, False)
    prepare(a.out, model=a.model, material=asdict(p), hashes=hashes, inputs=paths, length=0 if a.radial else 6,
            order=a.order if a.radial else None, temperature=a.temperature, size=a.size,
            targets=a.targets, broadening=1., streams=None)
    temp = a.temperature
    mid = [problem(p, lat, t, a.size) for t in [9., 7.5]] if temp == 6. else []
    q = problem(p, lat, temp, a.size)
    fine = problem(p, lat, temp, a.size*2)
    test = problem(p, high, temp, a.size*2)
    table, stashed, residuals, proofs, trials = [], [], [], [], []
    seen = {}
    errors = (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError)

    def record(nu, j, how, state, calls, source):
        base, _, gf = evaluate(q, nu, state)
        fine_st, fine_method, fine_calls = solve(fine, nu, state, float(base["moment"]))
        row, proof, g = evaluate(test, nu, fine_st)
        if not np.isfinite(list(row.values())).all():
            raise ArithmeticError("Invalid states")
        s = fine_st.sigma[:256]
        if any(abs(mu-row["mu"]) < 1.e-5 and np.max(abs(sig-s)) < 1.e-4
               for mu, sig in seen.get(nu, [])):
            trials.append(dict(nu=nu, j=j, origin=source, why="same", mu=row["mu"]))
            return
        seen.setdefault(nu, []).append((row["mu"], s))
        idx = len(table)
        info = dict(model=a.model, nu=nu, start=j, index=idx, origin=source, method=how,
                    steps=calls, refined=fine_method, refine_calls=fine_calls,
                    vf=fine_st.vf, dmu=row["mu"]-base["mu"],
                    dmf=row["mu_f"]-base["mu_f"], dg=max(abs(g-gf)),
                    dsigma=max(abs(s-state.sigma[:256])), excluded=bool(proof["reason"]))
        table.append(dict(info, **{k: v for k, v in row.items() if k != "nu"}))
        proofs.append(dict(series=f"axis_{j}", model=a.model, nu=nu, **proof))
        stashed.append([g, s])
        residuals.append((nu, state))
        print(nu, j, source, row["mu"], info["dmu"], info["dg"], info["dsigma"], row["ds"], flush=True)

    for nu, j, st, m in initial:
        if nu not in a.targets:
            continue
        for seq in [[q], mid+[q]] if mid else [[q]]:
            try:
                state, how, count = continuation(seq, nu, st, m)
                record(nu, j, how, state, count, "direct" if len(seq) == 1 else "cool")
                break
            except errors as exc:
                trials.append(dict(nu=nu, j=j, origin="direct" if len(seq) == 1 else "cool", why=str(exc)))
    for nu in sorted(set(a.targets)-seen.keys()):
        candidates = sorted(residuals, key=lambda r: abs(nu-r[0]))
        for j, (x, st) in enumerate(candidates[:4], 2):
            try:
                state, r = continue_to(q, x, nu, st)
                record(nu, j, "path", state, r["calls"], f"from{x}")
                break
            except errors as exc:
                trials.append(dict(nu=nu, j=j, origin=f"from{x}", why=str(exc)))
    if not table:
        raise ArithmeticError("No roots")
    np.savez_compressed(a.out/"axis.npz", fields=np.array(stashed))
    write_csv(a.out/"steps.csv", table)
    write_csv(a.out/"witnesses.csv", proofs)
    json_dump(a.out/"attempts.json", dict(history=trials, missing=sorted(set(a.targets)-seen.keys())))
    print(len(table), len(seen), sorted(set(a.targets)-seen.keys()), flush=True)


if __name__ == "__main__":
    main()
