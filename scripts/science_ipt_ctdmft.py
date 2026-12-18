"""Independent SU(8) CT-HYB DMFT. Keep stochastic trajectories and a held-out residual check."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cascade_science.ctdmft import Medium, initial, iterate
from cascade_science.ipt_reference import Matsubara
from science_ipt_axis import configuration, interaction
from science_ipt_runs import digest, prepare
from science_ipt_weights import write_csv


def run(a):
    cfg = json.loads((a.axis/"run.json").read_text())["settings"]
    if "radial_order" in cfg:
        from cascade_science.thermal_hexagon import ThermalHexagon
        if cfg["length"] is not None or cfg["model"] == "rai":
            raise ValueError("Expected one analytic radial lattice, without a finite mesh")
        p, _, source = configuration(cfg["model"], 1, a.qmc)
        lat = ThermalHexagon(p, cfg["radial_order"], cfg["reduced"])
    else:
        p, lat, source = configuration(cfg["model"], cfg["length"], a.qmc)
    p = interaction(p, cfg)
    if cfg["source_sha256"] != source:
        raise ValueError("Axis source has changed")
    with (a.axis/"axis.csv").open() as f:
        table = {float(r["nu"]): r for r in csv.DictReader(f)}
    row = table[a.nu]
    file = a.axis / f"nu_{a.nu:+.4f}.npz"
    beta, gamma = cfg["beta"], cfg["gamma"]
    grid = Matsubara(beta, cfg["size"])
    if a.frequencies > grid.size:
        raise ValueError("Not enough Matsubara frequencies")
    projection = dict(support=a.support, spacing=a.spacing, stride=a.stride)
    params = {k: v for k, v in vars(a).items() if k not in ("out", "qmc", "axis", "restart")}
    prepare(a.out, axis=str(a.axis), source=source, settings=cfg,
            axis_hash=digest(file), restart=digest(a.restart) if a.restart else None, **params)
    if a.restart:
        restart = json.loads((a.restart.parent/"run.json").read_text())["settings"]["settings"]
        fields = ("model", "length", "size", "beta", "gamma", "parameters", "source_sha256")
        if any(restart.get(k) != cfg.get(k) for k in ("radial_order", "reduced")):
            raise ValueError("Incompatible radial quadrature")
        if any(restart[k] != cfg[k] for k in fields):
            raise ValueError("A restart requires the same Hamiltonian, temperature and grids")
        with np.load(a.restart, allow_pickle=False) as x:
            if len(x["delta"]) != grid.size or a.nu != float(x["nu"]) or len(x["bath"]) != a.intervals+1:
                raise ValueError("Incompatible restart")
            medium = Medium(float(x["mu_f"]), float(x["mu_c"]), x["delta"], x["bath"])
    else:
        with np.load(file, allow_pickle=False) as x:
            sigma, vf = x["sigma"], float(x["vf"])
        mf, mc = float(row["mu_f"]), float(row["mu_c"])
        if not a.nu:
            mf = mc = 0.
        medium = initial(lat, grid, gamma, mf, mc, mf-7*p.u*vf/8, sigma,
                         float(row["moment"]), a.intervals)
    if not a.nu:
        medium = Medium(0., 0., 1j*medium.delta.imag, .5*(medium.bath+medium.bath[::-1]))
    rows, samples = [], []
    for step in range(a.steps+a.verify):
        final = step >= a.steps
        if step == a.steps:
            if samples:
                medium = Medium(*(np.mean(x, axis=0) for x in
                                zip(*[(m.mu_f, m.mu_c, m.delta, m.bath) for m in samples])))
            np.savez_compressed(a.out / "frozen.npz", nu=a.nu, **vars(medium))
        opt = dict(seed=a.seed+step, chains=a.chains, warm=a.warm, blocks=a.blocks,
                   draws=a.draws*(a.scale if final else 1), skip=a.skip, workers=a.workers,
                   frequencies=a.frequencies)
        incoming = medium
        medium, point, est, delta, bath, dg = iterate(
            p, lat, grid, gamma, a.nu, incoming, alpha=a.mix, options=opt,
            projection=projection, fixed=final, symmetric=not a.nu, enforce=a.enforce)
        rows.append(dict(step=step, held_out=final, **point))
        if a.steps-a.average <= step < a.steps:
            samples.append(medium)
        # Plain keys are the restart state. Samples refer to the explicit input.
        np.savez_compressed(a.out / f"step_{step:03d}.npz", samples=est.samples, green=est.green,
                            charge2=est.charge2, delta_out=delta, bath_out=bath, acceptance=est.acceptance,
                            delta_in=incoming.delta, bath_in=incoming.bath,
                            mu_f_in=incoming.mu_f, mu_c_in=incoming.mu_c,
                            nu=a.nu, dg=dg, **vars(medium))
        print("test" if final else "step", step, *(round(point[k], 6) for k in
              ("mu_f", "mu_c", "n", "pair", "dcharge", "dhartree", "ddelta", "dnf_proj",
               "a", "b", "jac", "rms_fit", "noise")), flush=True)
    write_csv(a.out / "steps.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("axis", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("nu", type=float)
    parser.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    parser.add_argument("--restart", type=Path)
    parser.add_argument("--enforce", action="store_true", help="Constrain both equal-time moments")
    for key, v in dict(steps=32, average=12, verify=4, chains=8, workers=8, warm=1500,
                       blocks=8, draws=400, skip=48, frequencies=32, scale=5, intervals=8192,
                       seed=41691, stride=1, support=500., spacing=1., mix=.5).items():
        parser.add_argument("--"+key, type=type(v), default=v)
    a = parser.parse_args()
    if not (0 < a.mix <= 1) or a.chains < 2 or not 0 <= a.average <= a.steps or a.verify < 1:
        parser.error("Require 0 < mix <= 1, >=2 chains, valid average and held-out measurements")
    run(a)


if __name__ == "__main__":
    main()
