"""Matched seeds, identical mixing schedules and controlled microscopic perturbations."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from cascade_science.thf_reference import Lattice
from science_ipt_branches import BETA, start
from science_ipt_replay import setup, evaluate, rel
from science_ipt_runs import prepare, digest, json_dump
from science_ipt_weights import write_csv


def run(folder, out, cpu_cases):
    cfg, p, _ = setup(folder)
    import dmft_ipt as cpu
    from ipt_gpu import solve_gpu, solve_resident, solve_accelerated
    seedfiles = [folder/"cpu"/f"nu_{x:+.2f}.npz" for x in (.8, 1.7, 1.9)]
    sources = {f.name: digest(f) for f in seedfiles}
    schedule = [1, 1001, 1002, 95117]
    prepare(out, sources=sources, schedule=schedule, fixed_eta=.25, cpu_cases=cpu_cases)
    independent = Lattice.build(p, 6)
    rows, failures = [], []
    for dw in [.25, .0625]:
        w = cpu.grid(300., dw)
        lat = cpu.Lattice(*cpu.sample_BZ_direct(6), cpu.SBhamiltonian(), w, BETA, 1.)
        cfg["dw"] = dw
        for path in seedfiles:
            prev = float(path.stem[3:])
            target = .9 if prev == .8 else 1.8
            mu, dm, sig = start(path, w)
            starts = [("original", mu, sig), ("ulp_up", np.nextafter(mu, np.inf), sig),
                      ("ulp_down", np.nextafter(mu, -np.inf), sig),
                      ("high", mu, sig*(1+1e-12)), ("low", mu, sig*(1-1e-12))]
            for name, x, s in starts:
                np.savez(out/f"{dw}_{prev}_{name}.npz", mu=x, dm=dm, sig=s, w=w)
            jobs = {"fp64": solve_gpu}
            if dw == .25:
                jobs.update(mixed=partial(solve_resident, mixed=True), accelerated=solve_accelerated)
                if cpu_cases and prev == 1.7:
                    jobs["cpu"] = cpu.solve
            for stream in schedule:
                ref = first = None
                for mode, solver in jobs.items():
                    if mode == "cpu" and stream not in (1, 1001):
                        continue
                    for name, x, s in starts:
                        if mode != "fp64" and name != "original" and (mode != "cpu" or name == "ulp_down"):
                            continue
                        seed = out/f"{dw}_{prev}_{name}.npz"
                        case = dict(dw=dw, origin=prev, nu=target, stream=stream, engine=mode,
                                    perturbation=name, dmu=x-mu, rel_initial=rel(s, sig))
                        try:
                            r = solver(target, seed=seed, mix=-1, amix=(.05, .2), eta=.25, dw=dw,
                                       maxit=130, rng_seed=stream, verbose=False)
                            scores = evaluate(r, target, p, cfg, lat, independent, None)
                        except (ValueError, ArithmeticError, RuntimeError) as e:
                            failures.append(dict(case, error=str(e)))
                            continue
                        history = r["hist"]
                        spectrum = -r["Gf"].imag/np.pi
                        raw = gaussian_filter1d(spectrum, 1./dw)
                        if mode == "fp64" and name == "original":
                            ref, first = spectrum, history
                        row = dict(**case, size=len(history), **{key: scores[key] for key in
                                   ["verified", "valid", "ds", "dd", "charge_error", "mu", "nf", "weight",
                                    "weiss", "peak", "margin"]}, max_charge=float(abs(history[:, 9]-target).max()),
                                   first_mu=None, first_nf=None, first_jump=None, rel=None, blurred=None)
                        if ref is not None:
                            k = min(len(first), len(history))
                            jump = np.flatnonzero(abs(history[:k, 1]-first[:k, 1]) > .001)
                            row.update(first_mu=abs(first[0, 1]-history[0, 1]),
                                       first_nf=abs(first[0, 3]-history[0, 3]),
                                       first_jump=int(jump[0]+1) if len(jump) else None,
                                       rel=rel(spectrum, ref), blurred=rel(raw, gaussian_filter1d(ref, 1./dw)))
                        rows.append(row)
                        file = f"trace_{dw}_{prev}_{stream}_{mode}_{name}.npz"
                        np.savez_compressed(out/file, hist=history, f=spectrum)
                print(dw, prev, stream, len(rows), len(failures), flush=True)
    write_csv(out/"pairs.csv", rows)
    json_dump(out/"failures.json", failures)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cpu-cases", action="store_true")
    a = p.parse_args()
    run(a.folder, a.out, a.cpu_cases)


if __name__ == "__main__":
    main()
