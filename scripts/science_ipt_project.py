"""Compare causal noise regularizers on the exact same frozen measurements, without feedback."""
import argparse
import json
from pathlib import Path

import numpy as np

from cascade_science.bath import hybridization
from cascade_science.ctdmft import project
from cascade_science.impurity_projection import constrained
from cascade_science.ipt_reference import Matsubara, moment
from science_ipt_ctcheck import lattice, read, se
from science_ipt_runs import digest, prepare
from science_ipt_weights import write_csv


def test(folder, qmc, seed_steps):
    setup = json.loads((folder/"run.json").read_text())["settings"]
    cfg = setup["settings"]
    p, lat, ids = lattice(cfg["model"], cfg["length"], qmc)
    if cfg["source_sha256"] != ids:
        raise ValueError("Incompatible model")
    with np.load(folder/"frozen.npz") as inp:
        delta, mf, mc, nu = (inp[k] for k in ("delta", "mu_f", "mu_c", "nu"))
    trials, values = [], []
    for r in read(folder/"steps.csv"):
        if r["held_out"] != "True":
            continue
        with np.load(folder/f"step_{int(r['step']):03d}.npz") as z:
            if not np.array_equal(delta, z["delta"]) or mf != z["mu_f"] or mc != z["mu_c"]:
                raise ValueError("Held-out measurements not at frozen input")
            trials.append(z["green"].mean(axis=(0, 1)))
            values.append(z["samples"].mean(axis=(0, 1)))
    if len(values) < 2*seed_steps:
        raise ValueError("Need disjoint reference sample")
    grid = Matsubara(cfg["beta"], cfg["size"])
    z = grid.z
    cases = (("pooled", slice(None), slice(None)), ("split", slice(0, seed_steps),
                                                     slice(seed_steps, None)))
    for label, train, hold in cases:
        n, d, order = np.mean(values[train], axis=0)
        obs = np.mean(trials[train], axis=0)
        validation = np.mean(trials[hold], axis=0)
        eval_order = np.mean(values[hold], axis=0)[2]
        if not nu:
            d, n = d-n+.5, .5
            obs, validation = 1j*obs.imag, 1j*validation.imag
        level = float(mf)-7*p.u*(n-.5)
        for stride in (1, 2):
            plain = project(z, level, moment(n, d, p.u), delta, obs, stride=stride)
            fit = constrained(grid, float(mf), p.u, delta, obs, n, d, stride=stride)
            for method, s in [("base", plain), ("equal_time", fit.sigma)]:
                g = 1/(z+level-delta-s)
                out, gf, gc = hybridization(lat, z, float(mc), cfg["gamma"], level, s)
                dn = grid.occ(g)-n
                dp = grid.trace(s*g)/(7*p.u)-(d-n*n)
                k = -8*grid.beta*grid.trace(g*delta)
                dcharge = 8*grid.trace(gf)+16*grid.trace(gc)-float(nu)
                def rms(dx):
                    return np.sqrt(np.mean(abs(dx)**2))
                yield dict(series=folder.parent.name, nu=float(nu), sample=label, stride=stride,
                           method=method, dn=dn, dp=dp, both=max(abs(dn), abs(dp)) < 5.e-5,
                           err_order=k-eval_order, train_rms=rms(g[:len(obs):stride]-obs[::stride]),
                           test_rms=rms(g[:len(obs)]-validation), test_se=rms(se(trials[hold])),
                           test_odd=rms(g[1:len(obs):2]-validation[1::2]), charge=dcharge,
                           lat_max=abs(gf[:len(obs)]-validation).max(), delta_max=abs(out-delta).max(),
                           sigma0_re=s[0].real, sigma0_im=s[0].imag)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("scans", type=Path, nargs="+")
    ap.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()
    if a.steps < 2:
        ap.error("Need multiple independent held-out repeats")
    prepare(a.out, source={str(f): digest(f/"scan.csv") for f in a.scans}, seed_steps=a.steps)
    data = []
    for src in a.scans:
        for entry in read(src/"scan.csv"):
            folder = src/f"{float(entry['nu']):+.4f}"
            data.extend(list(test(folder, a.qmc, a.steps)))
        print(src, "finished", flush=True)
    write_csv(a.out/"regularization.csv", data)
    for mode in ("pooled", "split"):
        for stride in (1, 2):
            for key in ("base", "equal_time"):
                rows = [r for r in data if (r["sample"], r["stride"], r["method"]) == (mode, stride, key)]
                print(mode, stride, key, len(rows), sum(r["both"] for r in rows),
                      *[round(np.sqrt(np.mean([r[k]**2 for r in rows])), 7) for k in
                        ("dn", "dp", "test_rms", "test_odd", "err_order", "charge", "delta_max")])


if __name__ == "__main__":
    main()
