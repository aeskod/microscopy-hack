"""Finite Matsubara exclusion test on exact systems, selected curves or the full atlas."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from cascade_science.exact_impurity import solve
from cascade_science.ipt_reference import moment, pair_min
from cascade_science.matsubara_bounds import enclose
from science_ipt_axis import configuration
from science_ipt_runs import KB, digest, json_dump, prepare
from science_ipt_weights import write_csv


ERRORS = {"central": (0., 0., 0.), "small": (1e-9, 1e-5, 1e-6),
          "medium": (1e-7, 1e-3, 1e-3), "large": (1e-6, 1e-2, 1e-2)}


def positive_controls():
    rows = []
    for u, mu, e, v, beta in [(58.16, mu, e, v, 1.) for mu in (0., 30., 78., 153.)
                               for e in (-8., 0.) for v in (0., 2., 12.)] + [
            (1., .5, -2., 3., .3), (58.16, 30., 0., 0., 10.), (80., -2., 5., 18., .1)]:
        r = solve(8, beta, u, mu, e, v)
        z = (np.arange(512)+.5)*(2j*np.pi/beta)
        g = r.green(z)
        s = z+mu-7*u*(r.n-.5)-v**2/(z-e)-1/g
        for length in (16, 64, 128, 256, 512):
            box = enclose(g[:length], s[:length], beta, u, mu, v*v, 1e-11, 1e-7)
            true_t = 7*u*(r.pair-r.n**2)
            m = moment(r.n, r.pair, u)
            if not (not box.reason and box.n_min <= r.n <= box.n_max and
                    box.s_min <= m <= box.s_max and box.trace_min <= true_t <= box.trace_max and
                    r.pair-pair_min(r.n) <= box.margin_max+1e-10):
                raise ArithmeticError(f"Rejected exact specimen: {box}, {u}, {mu}, {e}, {v}, {beta}")
            rows.append(dict(u=u, mu_f=mu, e=e, hybrid=v, beta=beta, length=length,
                             n=r.n, pair=r.pair, margin=r.pair-pair_min(r.n), **asdict(box)))
    return rows


def records(source, qmc):
    cfg = json.loads((source/"run.json").read_text())["settings"]
    if (source/"axis.csv").exists():
        p, lat, hashes = configuration(cfg["model"], cfg["length"], qmc)
        if cfg["source_sha256"] != hashes or cfg["parameters"] != asdict(p):
            raise ValueError("Changed model or input")
        with (source/"axis.csv").open() as f:
            for row in csv.DictReader(f):
                nu = float(row["nu"])
                with np.load(source / f"nu_{nu:+.4f}.npz") as z:
                    yield (cfg["model"], nu, cfg["beta"], cfg["gamma"], p, lat,
                           row, float(z["vf"]), z["z"], z["sigma"], cfg["size"])
    else:
        info = json.loads((source/"status.json").read_text())
        with (source/"atlas.csv").open() as f:
            table = {(r["model"],float(r["nu"])): r for r in csv.DictReader(f)}
        for name, item in info.items():
            p, lat, hashes = configuration(name, cfg["length"], qmc)
            if (item["parameters"] != asdict(p) or any(cfg["source_hashes"][k] != v
                    for k, v in hashes.items()) or not p.w):
                raise ValueError("Changed model or missing static shift")
            with np.load(source/(name+".npz")) as z:
                for nu, s in zip(z["nu"], z["sigma"], strict=True):
                    row = table[name, nu]
                    vf = nu-float(row["shift"])/p.w
                    yield (name, nu, 1/(KB*11.6), cfg["gamma"], p, lat, row, vf, z["z"], s, cfg["size"])


def examine(source, qmc, dense):
    for name, nu, beta, gamma, p, lat, row, vf, z, sigma, size in records(source, qmc):
        expected = 1j*(np.arange(size)+.5)*(2*np.pi/beta)
        if z.shape != (size,) or sigma.shape != z.shape or not np.array_equal(z, expected):
            raise ValueError("Missing, shifted or reordered Matsubara frequencies")
        mf = float(row["mu_f"])
        mc = float(row["mu_c"])
        hf, hc = p.w*(nu-vf), p.w*vf+p.v*(nu-vf)
        if abs(mf-(mc+hc-hf)) > 1e-10:
            raise ValueError("Inconsistent local chemical potential")
        static = hc-hf-7*p.u*vf/8
        g = lat.green(z+static-sigma+mc, z+1j*gamma+mc)[0]
        if abs(g[0]-complex(float(row["gf0_re"]), float(row["gf0_im"]))) > 2e-12:
            raise ValueError("Latent state mismatch")
        lengths = [n for n in (32, 64, 128, 256, 512, 1024, 2048) if n <= len(z)] if dense else [len(z)]
        for size in lengths:
            for stress, (eg, es, emu) in ERRORS.items():
                box = enclose(g[:size], sigma[:size], beta, p.u, mf, lat.variance, eg, es, emu)
                yield dict(series=source.name, model=name, nu=nu, size=size, stress=stress, eg=eg, es=es,
                           emu=emu, input_margin=row["margin"], **asdict(box))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("inputs", type=Path, nargs="+")
    ap.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    ap.add_argument("--dense", action="store_true")
    a = ap.parse_args()
    hashes = {str(src): {f.name: digest(f) for f in src.glob("*") if f.suffix in (".csv", ".json", ".npz")}
              for src in a.inputs}
    prepare(a.out, inputs=hashes, errors=ERRORS, dense=a.dense, rng=None)
    write_csv(a.out/"exact.csv", positive_controls())
    rows, stats = [], {}
    for src in a.inputs:
        trial = list(examine(src, a.qmc, a.dense))
        rows.extend(trial)
        for size in sorted({x["size"] for x in trial}):
            for key in ERRORS:
                s = [x for x in trial if x["size"] == size and x["stress"] == key]
                rejected = [r for r in s if r["reason"]]
                count = dict(total=len(s), rejected=len(rejected), maps=len({r["model"] for r in rejected}),
                             pairs=sum(r["reason"]=="pair" for r in rejected))
                stats[f"{src.name}/{size}/{key}"] = count
                if size >= 256:
                    print(src.name, size, key, count, flush=True)
    write_csv(a.out/"bounds.csv", rows)
    json_dump(a.out/"summary.json", stats)


if __name__ == "__main__":
    main()
