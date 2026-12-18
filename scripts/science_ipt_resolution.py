"""Refinement of the regulator independently of mesh spacing and phase."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from cascade_science.thf_reference import Lattice
from science_ipt_branches import BETA, inputs, polish, start
from science_ipt_replay import setup, rel
from science_ipt_runs import prepare, digest, json_dump
from science_ipt_weights import write_csv


def decimate(path, p, out):
    """All decimations share the very same self-energy at their common nodes."""
    with np.load(path, allow_pickle=False) as z:
        w, sig, dm, mu = (z[x] for x in ("w", "sig", "dm", "mu"))
        if not bool(z["converged"]) or w[1]-w[0] != .03125:
            raise ValueError("Use the converged 'eighth' reference")
    lat = Lattice.build(p, 6)
    vf, vc = 2*dm[8:, 8:].trace().real-4, 2*dm[:8, :8].trace().real-8
    f = w - p.w*vc - 7*p.u*vf/8 - sig
    c = w - p.w*vf - p.v*vc + 1j
    gf, gc = lat.green(f + mu, c + mu)
    rows = []
    for factor in (8, 4, 2, 1):
        h = factor * (w[1] - w[0])
        # Use [-W,W) so all phase shifts have the same number of nodes.
        for phase in range(factor):
            sl = slice(phase, -1, factor)
            a = -gf[sl].imag/np.pi
            b = -gc[sl].imag/np.pi
            q = h * expit(-BETA*w[sl]) @ (8*a+16*b) + 16/(np.pi*w[-1])-12
            rows.append(dict(dw=h, phase=phase/factor, mass=h*a.sum(), nu=q, mu=float(mu)))
        use = np.flatnonzero(w[::factor] < 40)*factor
        weights = -h * expit(-BETA*w[use])/np.pi
        f0, c0 = f[use], c[use]
        def residual(x):
            g, d = lat.green(f0 + x, c0 + x)
            return (8*g.imag+16*d.imag) @ weights + 16/(np.pi*w[-1]) - 12 - 1.8
        xs = np.linspace(mu-1.2, mu+1.2, 601)
        ys = np.array([residual(t) for t in xs])
        loc = np.flatnonzero(np.signbit(ys[:-1]) != np.signbit(ys[1:]))
        roots = [brentq(residual, xs[j], xs[j+1]) for j in loc]
        np.savez(out / f"charge_{factor}.npz", mu=xs, residual=ys, roots=roots)
        print("step", h, "roots", roots, "min slope", np.min(np.diff(ys)/np.diff(xs)), flush=True)
    write_csv(out / "phases.csv", rows)


def crosscheck(folder, out, p):
    """Fresh CPU and CUDA solutions at matched seeds, with ordinary tolerances tightened."""
    from dmft_ipt import grid, solve
    from ipt_gpu import solve_hybrid
    cases = inputs(folder, 1.8)
    results = []
    for step in (.25, .0625):
        w = grid(300, step)
        for origin in ("cpu", "fp64"):
            mu, dm, sig = start(cases[origin], w)
            seed = out / f"seed_{origin}_{step}.npz"
            np.savez(seed, mu=mu, dm=dm, sig=sig, w=w)
            for engine, solver in (("cuda", solve_hybrid), ("cpu", solve)):
                r = solver(1.8, dw=step, seed=seed, mix=.1, eta=.25, maxit=350, tol_sig=1e-5,
                           tol_dm=1e-6, verbose=False)
                np.savez_compressed(out / f"{origin}_{step}_{engine}.npz", **r)
                if engine == "cuda":
                    comparison = -r["Gf"].imag
                obs = -r["Gf"].imag
                row = dict(start=origin, dw=step, engine=engine, declared=bool(r["converged"]),
                           mu=r["mu"], nu=r["nu"], iterations=len(r["hist"]),
                           ds=r["hist"][-1, 7], dd=r["hist"][-1, 8],
                           weight=np.trapezoid(obs/np.pi, w), vs_cuda=rel(obs, comparison))
                results.append(row)
                print(row, flush=True)
    write_csv(out / "paired.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["decimate", "paired", "regulator"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fine", type=Path)
    a = parser.parse_args()
    cfg, p, _ = setup(a.folder)
    starts = inputs(a.folder, 1.8)
    if a.action == "decimate" and not a.fine:
        parser.error("--fine must point to the converged eighth-grid checkpoint")
    prepare(a.out, settings=cfg, seeds={k: digest(v) for k, v in starts.items()},
            fine=digest(a.fine) if a.fine else None, mix=.1, rng=None)
    if a.action == "decimate":
        decimate(a.fine, p, a.out)
    elif a.action == "paired":
        crosscheck(a.folder, a.out, p)
    else:
        rows = []
        for eta in (.125, .0625, .03125):
            for ratio in (2, 4, 8):
                step = eta/ratio
                if step < .0078125:
                    continue
                for tag in ("cpu", "fp64", "accelerated", "right"):
                    file = a.out / f"eta{eta}_r{ratio}_{tag}.npz"
                    row = dict(eta=eta, ratio=ratio, dw=step, start=tag)
                    try:
                        result = polish(1.8, starts[tag], (6, 300., step, eta), p, file, 350)
                        row.update(result)
                    except (FloatingPointError, ValueError, ZeroDivisionError) as exc:
                        row.update(verified=False, error=str(exc))
                    rows.append(row)
                    print(row, flush=True)
        json_dump(a.out / "results.json", rows)


if __name__ == "__main__":
    main()
