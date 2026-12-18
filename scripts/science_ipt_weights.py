"""Spectral weight, charge and symmetry checks on all released (unmirrored) rows."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from science_ipt_runs import KB, CONTROL, data_path, digest, json_dump, prepare


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scan(path):
    with np.load(path, allow_pickle=False) as z:
        w, nu, mu, nf = (z[k] for k in ("w", "nu", "mu", "n_f"))
        params = json.loads(str(z["params_json"]))["thf"]
        if "mean field lmf" not in str(z["solver"]) or float(z["T_K"]) != 11.6:
            raise ValueError(f"Unexpected solver: {path}")
        f = expit(-w / (KB * float(z["T_K"])))
        af, ac, sig = z["A_f"].astype(float) / 4, z["A_c"].astype(float) / 8, z["sigma"].astype(complex)
    if not (np.array_equal(w, np.arange(-1200, 1201) / 4) and
            np.all(np.abs(nu - np.round(nu, 1)) < 1e-4) and np.all(np.diff(nu) > 0)):
        raise ValueError(f"Unexpected grid: {path}")
    if not (np.isfinite([nu, mu, nf]).all() and np.isfinite([af, ac, sig]).all()):
        raise ValueError(f"Invalid data: {path}")
    dw = w[1] - w[0]
    # Match the code's occupied rectangle rule. Separately test trapezoidal normalization.
    nc = (ac @ f) * dw + 1 / (np.pi * w[-1])
    nfint = (af @ f) * dw
    charge = 8 * nfint + 16 * nc - 12
    vf = 8 * nf - 4
    intrinsic = mu - params["WAV"] * vf - params["V"] * (nu - vf)
    fw = np.trapezoid(af, w, axis=1)
    cw = np.trapezoid(ac, w, axis=1)
    # Integral of each of two interlaced subgrids, not independent samples.
    parity = 2 * dw * (np.sum(af[:, ::2], axis=1) - np.sum(af[:, 1::2], axis=1))
    for i in range(len(nu)):
        yield dict(model=path.stem, nu=round(nu[i], 1), attained=nu[i], mu=mu[i],
                   mu_int=intrinsic[i], nf=nf[i], dnf=nfint[i]-nf[i], dnu=charge[i]-nu[i],
                   wf=fw[i], wc=cw[i], parity=parity[i], min_af=af[i].min(),
                   min_ac=ac[i].min(), im_max=sig[i].imag.max(),
                   step_mu=mu[i]-mu[i-1] if i else 0.,
                   step_nu=nu[i]-nu[i-1] if i else 0.,
                   u=params["U"], theta=params["THETA"])


def summary(rows):
    def column(key):
        return np.array([row[key] for row in rows])
    out = {"n": len(rows)}
    for k in ["wf", "wc", "dnu", "dnf", "parity", "min_af", "min_ac", "im_max"]:
        a = column(k)
        out[k] = np.quantile(a, [0, .05, .5, .95, 1]).tolist()
    for tol in (.001, .01, .05, .1):
        for key in ("wf", "wc"):
            out[f"{key}_excess_{tol}"] = int(np.sum(column(key) > 1 + tol))
            out[f"{key}_deficit_{tol}"] = int(np.sum(column(key) < 1 - tol))
    out["decreasing_full_mu"] = int(np.sum(column("step_mu") < 0))
    out["worst_f"] = sorted(rows, key=lambda r: -abs(r["wf"] - 1))[:3]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    paths = sorted((data_path() / "theory/ipt").glob("*.npz"))
    if len(paths) != 86:
        raise ValueError(f"Expected 86 source files, got {len(paths)}")
    prepare(a.out, sha256={x.name: digest(x) for x in paths}, gamma_c=1, rng=None)
    rows = [row for path in paths for row in scan(path)]
    write_csv(a.out / "weights.csv", rows)
    groups = {"all": summary(rows), "control": summary([r for r in rows if r["model"] == CONTROL]),
              "neutral": summary([r for r in rows if r["nu"] == 0])}
    json_dump(a.out / "summary.json", groups)
    for label, s in groups.items():
        print(label, {k: s[k] for k in ("n", "wf", "wc", "dnu", "wf_excess_0.01",
                                        "wf_deficit_0.01", "decreasing_full_mu")})
        print("worst f:", s["worst_f"][0])


if __name__ == "__main__":
    main()
