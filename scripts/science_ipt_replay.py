"""Audit saved states independently of the stopping flag, with no further mixing."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from cascade_science.ipt_reference import moment, pair_min
from cascade_science.thf_reference import Lattice, Model
from science_ipt_runs import ORIGINAL, data_path, digest, json_dump, prepare
from science_ipt_weights import write_csv


def setup(folder):
    cfg = json.loads((folder / "run.json").read_text())["settings"]
    for key in list(os.environ):
        if key.startswith("IPT_"):
            del os.environ[key]
    os.environ.update(IPT_TERMS="lmf", IPT_NPROC="4", IPT_BACKEND="numba", IPT_T0="0")
    ref = None
    if cfg["model"] == "rai":
        p = Model()
    else:
        path = folder / "params.json"
        os.environ["IPT_PARAMS"] = str(path.resolve())
        p = Model.from_params(json.loads(path.read_text())["thf"])
        with np.load(data_path() / "theory/ipt" / (cfg["model"] + ".npz")) as z:
            if str(z["params_json"]) != path.read_text():
                raise ValueError("Mismatched control parameters")
            ref = {round(v, 1): (f, c) for v, f, c in zip(z["nu"], z["A_f"], z["A_c"], strict=True)}
    sys.path.insert(0, str(ORIGINAL))
    return cfg, p, ref


def rel(x, y):
    return float(np.linalg.norm(x-y) / np.linalg.norm(y))


def evaluate(z, target, p, cfg, lat, independent, ref):
    import dmft_ipt as cpu
    import ipt
    w, dm, sig, mu = z["w"], z["dm"], z["sig"], float(z["mu"])
    n_in = np.trace(dm[8:, 8:]).real / 4
    if (not np.array_equal(lat.w, w) or z["terms"].tolist() != ["lmf"] or
            not np.allclose([z["U"], z["T"], z["sample_len"], z["eta"], z["eta_s"], z["gamma_c"]],
                            [p.u, cfg["T"], cfg["sample_len"], cfg["eta"], 0, 1], atol=1e-12, rtol=0)):
        raise ValueError("Wrong grid or model")
    h = cpu.mean_field_terms({"up": dm, "down": dm}, "up")
    obs = lat.green_sum(mu, sig, h, n_in)
    dnew = obs["dm"].copy()
    n = obs["nf"]
    dnew[8:, 8:] = n * np.eye(4)
    beta = float(z["beta"])
    snew, diag = cpu._ipt_consistent(obs["Gf"], sig, mu, n_in, n, w, beta, cfg["eta"])
    ds = abs(snew-sig).max() / max(abs(snew).max(), 1e-9)
    dd = abs(dm-dnew).max()
    vf, vc = 8*n_in-4, 2*dm[:8, :8].trace().real-8
    mc = mu - p.w*vf - p.v*vc
    mf = mu - p.w*vc
    gf, gc = independent.green(w + mf - 7*p.u*(n_in-.5) - sig, w + mc + 1j)
    original = z["Gloc"]
    avg = np.array([original[:, 8:].mean(axis=1), original[:, :8].mean(axis=1)])
    f, c = -4*avg[0].imag/np.pi, -8*avg[1].imag/np.pi
    # Independently evaluate the equal-time identity, keeping all signs.
    d = n*n - np.trapezoid(expit(-beta*w)*(sig*gf).imag, w) / (7*np.pi*p.u)
    s0 = moment(n, d, p.u)
    base = 1 / gf - mu + 7*p.u*(n_in-.5) + sig
    rho0 = -(1 / (base + diag["mut"])).imag / np.pi
    s2 = ipt.sigma2(np.maximum(rho0, 0), w, beta, p.u, 8)
    b = ipt.b_func(w, mu, diag["mut"], diag["n0"], beta, p.u, 8, cfg["eta"])
    raw = diag["a"] * s2 / (1-b*s2)
    charge = abs(obs["nu"]-target)
    valid = bool(z["converged"]) and abs(float(z["nu"])-target) < 1e-4
    row = dict(nu=target, declared=bool(z["converged"]), valid=valid,
               verified=bool(valid and ds < .005 and dd < .0005 and charge < 1e-4),
               mu=mu, mu_c=mc, mu_f=mf, mt=diag["mut"], nf=n, pair=d,
               margin=float(d-pair_min(n)), margin_old=float(z["hist"][-1, 5]-pair_min(z["hist"][-1, 3])),
               ds=ds, dd=dd, charge_error=charge, density_error=abs(vf+vc-target),
               original_green=rel(obs["Gloc"], original), reference_green=rel(np.array([gf, gc]), avg),
               pair_error=abs(d-diag["nn"]), weight=np.trapezoid(f, w)/4,
               c_weight=np.trapezoid(c, w)/8, weiss=np.trapezoid(rho0, w),
               weiss_min=rho0.min(), s_im_max=raw.imag.max(), sigma_moment=s0,
               sigma_weight=np.trapezoid(-sig.imag/np.pi, w),
               sigma0_re=float(np.trapezoid((-sig.imag/np.pi)/(1j*np.pi/beta-w), w).real),
               sigma0_im=float(np.trapezoid((-sig.imag/np.pi)/(1j*np.pi/beta-w), w).imag),
               midpoint=beta / np.pi * np.trapezoid(f/(8*np.cosh(.5*beta*w)), w),
               min_density=np.linalg.eigvalsh(dm).min(), max_density=np.linalg.eigvalsh(dm).max(),
               peak=w[np.argmax(f)], af_delta=None, ac_delta=None)
    if ref is not None and target in ref and w[-1] >= 300 and cfg["T"] == 11.6:
        # Report a difference on the released grid, with no extrapolation.
        common = np.arange(-1200, 1201) / 4
        row.update(af_delta=rel(np.interp(common, w, f), ref[target][0]),
                   ac_delta=rel(np.interp(common, w, c), ref[target][1]))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    cfg, p, ref = setup(a.folder)
    import dmft_ipt as cpu
    w = cpu.grid(cfg["width"], cfg["dw"])
    lat = cpu.Lattice(*cpu.sample_BZ_direct(cfg["sample_len"]), cpu.SBhamiltonian(), w,
                      1/(cpu.KB * cfg["T"]), 1.)
    independent = Lattice.build(p, cfg["sample_len"])
    files = sorted(a.folder.glob("*/nu_*.npz"))
    if not files:
        parser.error("No states to check")
    prepare(a.out, parameters=cfg, source_hashes={str(f.relative_to(a.folder)): digest(f) for f in files})
    summary = {}
    for engine in sorted(set(f.parent.name for f in files)):
        rows = []
        for file in (f for f in files if f.parent.name == engine):
            with np.load(file, allow_pickle=False) as z:
                rows.append(evaluate(z, float(file.stem[3:]), p, cfg, lat, independent, ref))
        write_csv(a.out / f"{engine}.csv", rows)
        good = [r for r in rows if r["verified"]]
        metrics = dict(total=len(rows), valid=sum(r["valid"] for r in rows), verified=len(good),
                       rejected=[r["nu"] for r in rows if not r["verified"]],
                       negative=[r["nu"] for r in good if r["margin"] < -1e-5])
        for key in ("ds", "dd", "charge_error", "reference_green", "original_green", "pair_error",
                    "margin", "weight", "weiss", "weiss_min", "s_im_max", "min_density", "max_density"):
            if good:
                metrics[key] = np.quantile([r[key] for r in good], [0, .5, 1]).tolist()
        summary[engine] = metrics
        print(engine, len(good), metrics["rejected"], "negative", metrics["negative"],
              "independent", metrics.get("reference_green"), flush=True)
    json_dump(a.out / "summary.json", summary)


if __name__ == "__main__":
    main()
