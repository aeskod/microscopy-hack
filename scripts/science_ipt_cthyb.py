"""Compare an independent CT-HYB sampler with exact small baths or archived IPT baths."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cascade_science.bath import time_bath
from cascade_science.cthyb import simulate, discrete_bath
from cascade_science.exact_impurity import solve
from cascade_science.ipt_reference import pair_min
from science_ipt_axis import configuration
from science_ipt_runs import digest, prepare, json_dump
from science_ipt_weights import write_csv


def axis_cases(axis, targets, intervals, qmc):
    settings = json.loads((axis / "run.json").read_text())["settings"]
    p, lat, source = configuration(settings["model"], settings["length"], qmc)
    if settings["source_sha256"] != source:
        raise ValueError("Input changed")
    with (axis / "axis.csv").open() as f:
        table = {float(r["nu"]): r for r in csv.DictReader(f)}
    beta = settings["beta"]
    for target in targets:
        row = table[target]
        file = axis / f"nu_{target:+.4f}.npz"
        with np.load(file, allow_pickle=False) as a:
            sigma = a["sigma"]
            level = float(row["mu_f"]) - 7*p.u*float(a["vf"])/8
        bath, gf, _, checks = time_bath(lat, beta, float(row["mu_c"]), settings["gamma"],
                                        level, sigma, float(row["moment"]), intervals)
        if abs(gf[0] - complex(float(row["gf0_re"]), float(row["gf0_im"]))) > 1e-10:
            raise ArithmeticError("Saved bath does not reproduce the tested Green function")
        checks.update(archive=digest(file))
        yield (f"{target:.4f}", 8, beta, p.u, float(row["mu_f"]), bath,
               float(row["nf"]), float(row["pair"]), gf, checks)


def validations(intervals, frequencies):
    for j, (nf, u, mu, e, v, beta) in enumerate([
            (2, 0, 1.1, 1.4, 1.8, 1.), (3, 5.7, -.5, .7, 2.7, 1.),
            (8, 58.16, 78., 0., 2., 1.), (8, 58.16, 0., 0., 6., 1.),
            (8, 58.16, 78., 0., 0., 1.), (8, 58.16, 86., -2., 8., 1.),
            (8, 58.16, 83., 2., 5., .25)]):
        r = solve(nf, beta, u, mu, e, v)
        z = (np.arange(frequencies if v else 0)+.5)*2j*np.pi/beta
        bath = discrete_bath(beta, [e], [v], intervals)
        yield (f"ed_{j}", nf, beta, u, mu, bath, r.n, r.pair, r.green(z), dict(energy=e, v=v))
    beta, mu = 1., 4.
    e, v = np.array([-40., -5., 2., 17., 30.]), np.array([13., 6., 3., 5., 7.])
    h = np.diag(np.r_[-mu, e])
    h[0, 1:] = h[1:, 0] = v
    w, vec = np.linalg.eigh(h)
    z = (np.arange(frequencies)+.5)*2j*np.pi/beta
    gf = 1/(z+mu-(v**2 / (z[:, None] - e)).sum(axis=1))
    n = (vec[0]**2 / (1+np.exp(beta*w))).sum()
    bath = discrete_bath(beta, e, v, intervals)
    yield "free_5", 8, beta, 0., mu, bath, n, n**2, gf, dict(energy=e.tolist(), v=v.tolist())


def describe(values):
    means = values.mean(axis=1)
    se = means.std(axis=0, ddof=1) / np.sqrt(len(means))
    mid = values.shape[1]//2
    parts = np.concatenate([values[:, :mid], values[:, -mid:]])
    within = parts.var(axis=1, ddof=1).mean(axis=0)
    between = parts.mean(axis=1).var(axis=0, ddof=1)
    ratio = np.sqrt(1 - 1/mid + between / np.maximum(within, 1e-30))
    delta = values[:, :mid].mean(axis=1) - values[:, -mid:].mean(axis=1)
    return means.mean(axis=0), se, ratio, delta.mean(axis=0), delta.std(axis=0, ddof=1)/np.sqrt(len(delta))


def run(a):
    config = {k: v for k, v in vars(a).items() if k not in ("out", "axis", "qmc")}
    hashes = {f.name: digest(f) for f in [a.axis / "axis.csv", a.axis / "run.json"]} if a.axis else {}
    prepare(a.out, axis=str(a.axis), inputs=hashes, **config)
    cases = (axis_cases(a.axis, a.targets, a.intervals, a.qmc) if a.axis else
             validations(a.intervals, a.frequencies))
    table, diagnostics = [], {}
    for i, (name, nf, beta, u, mu, bath, n, d, gf, checks) in enumerate(cases):
        count = min(len(gf), a.frequencies)
        r = simulate(beta, u, mu, bath, flavors=nf, seed=a.seed+i, chains=a.chains, warm=a.warm,
                     blocks=a.blocks, draws=a.draws, skip=a.skip, frequencies=count, workers=a.workers)
        np.savez_compressed(a.out / f"{name}.npz", samples=r.samples, green=r.green, bath=bath,
                            gf=gf[:count], acceptance=r.acceptance)
        quantities = np.concatenate((r.samples, r.green.real, r.green.imag), axis=2)
        mean, se, ratio, change, change_se = describe(quantities)
        ref = np.r_[n, d, 0., gf[:count].real, gf[:count].imag]
        labels = ["n", "D", "order", *[f"re{j}" for j in range(count)], *[f"im{j}" for j in range(count)]]
        for j, key in enumerate(labels):
            table.append(dict(case=name, flavors=nf, beta=beta, u=u, mu_f=mu, key=key,
                              reference=ref[j] if j != 2 else None, mean=mean[j], se=se[j],
                              z=(mean[j]-ref[j])/se[j] if se[j] and j != 2 else None,
                              split_r=ratio[j], early_minus_late=change[j], se_change=change_se[j]))
        diagnostics[name] = dict(**checks, seed=a.seed+i, max_order=r.max_order,
                                 acceptance=r.acceptance.tolist(), worst_r=float(ratio.max()),
                                 reference_margin=d-pair_min(n, nf),
                                 measured_margin=mean[1]-pair_min(mean[0], nf))
        print(name, "dn, dD", *(mean[:2]-ref[:2]), "se", *se[:2], "order", mean[2],
              "R", ratio.max(), "green0_error", abs(gf[0]-r.green[:, :, 0].mean()) if count else None,
              "table", checks.get("low_error"), flush=True)
    write_csv(a.out / "results.csv", table)
    json_dump(a.out / "diagnostics.json", diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--axis", type=Path, help="Directory from science_ipt_axis.py. Omit for exact checks.")
    parser.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    parser.add_argument("--targets", type=float, nargs="+", default=[0., .9, 1.8, 2., 2.8, 2.9, 3.3])
    for key, value in dict(chains=12, workers=8, warm=5000, blocks=32, draws=1000, skip=64,
                           frequencies=4, intervals=8192, seed=174893).items():
        parser.add_argument("--"+key, type=int, default=value)
    a = parser.parse_args()
    if a.chains < 2 or a.blocks < 4 or a.blocks % 2 or a.frequencies < 1 or len(set(a.targets)) != len(a.targets):
        parser.error("Multiple independent chains, even block count >= 4 and distinct targets required")
    run(a)


if __name__ == "__main__":
    main()
