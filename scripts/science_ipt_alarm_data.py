"""Rebuild Weiss and spectral-mass diagnostics from coarse fields only, for conditional refinement."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import expit

from cascade_science.thf_reference import Lattice, Model
from science_ipt_observable_bank import NU, release
from science_ipt_resolution_atlas import (State, load, locate, read_json, require, rows, unique)
from science_ipt_runs import KB, data_path, digest, json_dump, prepare
from science_ipt_weights import write_csv


def marked(root, entry, files):
    name, source, target, key = entry
    file = root/name/"states.csv"
    files[str(file)] = digest(file)
    out = {}
    with file.open(newline="") as f:
        for r in csv.DictReader(f):
            if (r["setting"], r["left"], r["right"]) != (key, source, target):
                continue
            k = (r["model"], float(r["nu"]))
            require(k not in out and r["verified"] == str(r["before_ok"] == r["after_ok"] == "True"), k)
            out[k] = r
    require(len(out) == 86*39, entry)
    return out


def device(root, row, params, inputs):
    path = Path(row["source"])
    if not path.is_dir():
        path = root/row["model"]
    for k in ("params.json", "status.json", "replay.csv", "states.npz"):
        inputs[str(path/k)] = digest(path/k)
    require(inputs[str(path/"status.json")] == row["sha"] and
            (path/"params.json").read_text() == params, path)
    status = read_json(path/"status.json")
    require(inputs[str(path/"replay.csv")] == status["replay"]
            and inputs[str(path/"states.npz")] == status["saved"], path)
    data = unique(rows(path/"replay.csv"))
    with np.load(path/"states.npz") as f:
        require(list(f["nu"]) == list(data) and len(data) == 39, path)
        w, af, ac, sig, dm = [f[k] for k in ("w", "af", "ac", "sigma", "dm")]
    states = {x: State(w, af[i], ac[i], sig[i], dm[i]) for i, x in enumerate(data)}
    return data, states


def variation(y, w, beta):
    """Difference of two interleaved rectangle rules on the same interval."""
    occ = expit(-beta*w)
    signed = y.copy()
    signed[1::2] *= -1
    return float(abs(2*np.trapezoid(signed, w))), float(abs(2*np.trapezoid(signed*occ, w)))


def features(p, lat, z, row, temp):
    w, s, dm = z.w, z.sigma, z.dm
    require(np.array_equal(w, np.arange(-1200, 1201)/4), "Wrong mesh")
    n_in = dm[8:, 8:].trace().real/4
    mu, mc, mf, mt = map(float, [row[k] for k in ("mu", "mu_c", "mu_f", "mt")])
    gf = lat.green(w+mf-7*p.u*(n_in-.5)-s, w+mc+1j)[0]
    a = -gf.imag/np.pi
    bath = -(1/(1/gf-mu+7*p.u*(n_in-.5)+s+mt)).imag/np.pi
    require(np.max(abs(a-z.af/4)) < 1.e-7 and bath.min() >= -1.e-10
            and abs(np.trapezoid(bath, w)-float(row["weiss"])) < 1.e-8, row["model"])
    beta = 1/(temp*KB)
    wb, nb = variation(bath, w, beta)
    wf, nf = variation(a, w, beta)
    ratio = max(float(row[k])/v for k, v in [("ds", .005), ("dd", .0005), ("charge_error", 1.e-4)])
    return dict(fmass=abs(float(row["weight"])-1), bmass=abs(float(row["weiss"])-1),
                wb=wb, nb=nb, wf=wf, fn=nf, bmax=float(bath.max()),
                bsharp=float(np.max(abs(np.diff(bath)))/bath.max()),
                ssharp=float(np.max(abs(np.diff(s)))/max(abs(s))), ratio=ratio,
                margin=float(row["margin"]), nf=float(row["nf"]), mc=mc, midpoint=float(row["midpoint"]),
                residual=float(row["density_error"]), iterations=float(row["iterations"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    root = data_path()/"theory/ipt"
    models = {p.stem: digest(p) for p in sorted(root.glob("*.npz"))}
    index = {r["name"]: float(r["theta"]) for r in rows(root/"index.csv")}
    require(len(models) == 86 and index.keys() == models.keys(), "Model mismatch")
    series = [(11.6, ("impact_all", "cpu", "eighth", "primary")),
              (6., ("impact6h", "device6_hybrid_retry", "device6_quarter", "cold"))]
    prepare(args.out, models=models, series=series, seed=None)
    files = {str(root/"index.csv"): digest(root/"index.csv")}
    folders = locate(args.root, read_json(args.out/"run.json"), files)
    cold = args.root/series[1][1][1]
    files[str(cold/"timings.csv")] = digest(cold/"timings.csv")
    paths = {r["model"]: r for r in rows(cold/"timings.csv")}
    marks = {t: marked(args.root, e, files) for t, e in series}
    result = []
    for j, (name, sha) in enumerate(models.items()):
        ref, params, _, _ = release(root/(name+".npz"))
        p = Model.from_params(read_json(folders[name]["cpu"]/"params.json")["thf"])
        lat = Lattice.build(p, 6)
        for t, (_, source, _, _) in series:
            if t > 10:
                data, fields = load(folders[name][source], source, params, ref, sha, files)
            else:
                data, fields = device(cold, paths[name], params, files)
            for x in NU:
                row, mark = data[x], marks[t][name, x]
                require(row["model"] == name and row["verified"] == mark["before_ok"], (name, t, x))
                info = features(p, lat, fields[x], row, t)
                result.append(dict(model=name, t=t, nu=x, theta=index[name], ok=row["verified"],
                                   fine=mark["after_ok"], verified=mark["verified"], w1=mark["transport"],
                                   width=mark["width"], fwhm=mark["resolution"], **info))
        print(j+1, name, flush=True)
    write_csv(args.out/"features.csv", result)
    json_dump(args.out/"inputs.json", files)


if __name__ == "__main__":
    main()
