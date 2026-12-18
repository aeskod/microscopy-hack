"""Separate branch choice, filling increments and frequency uncertainty around nu=3."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from cascade_science.exact_impurity import solve
from cascade_science.thermal_filter import midpoint
from science_ipt_axis import configuration
from science_ipt_center_independent import certified_bias, center_estimate, certify_filter, fit_filter
from science_ipt_ctcheck import heldout, read, se
from science_ipt_nested import BETA
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_third_axis import MODELS, CENTRAL
from science_ipt_weights import write_csv

MEASURES = ("mu_c", "mu_f", "mu", "nf", "pair", "minus_im", "midpoint")
OBS = {"mu_c": "mu_c", "mu_f": "mu_f", "mu": "mu", "nf": "nf", "pair": "pair",
       "minus_im": "gf0_im", "midpoint": "midpoint"}
LOW = [2.9, 2.8, 3., 2.7, 3.1]


def kernels():
    out = {}
    for n in (32, 48):
        w = fit_filter(n)
        cert = certify_filter(w)
        err = certified_bias(BETA, cert)
        if err >= 1.e-5:
            raise ArithmeticError("Unresolved minimax estimator")
        out[n] = (w, err)
    return out


def estimate(green, bank):
    values, error = midpoint(green, BETA, 2, 8)
    detailed, trunc = midpoint(green, BETA, 8, 16)
    weight, bound = bank[green.shape[-1]]
    other = center_estimate(green, weight)
    if max(error, trunc, bound) >= 1.e-5:
        raise ArithmeticError("Insufficient frequency support")
    return (("euler", values, error), ("long", detailed, trunc), ("lp", other, bound))


def controls(bank):
    for n in bank:
        z = 1j*np.pi/BETA*(1+2*np.arange(n))
        atom = solve(8, BETA, 57.33, 120., 6., 16.)
        poles = np.r_[0., np.geomspace(.00001, 1.e7, 1503)]
        g = 1/(z-poles[:, None])
        for label, e, obs in (("atomic", atom.poles, atom.green(z)), ("poles", poles, g)):
            t = np.exp(-.5*abs(e)*BETA)
            exact = BETA/np.pi*t/(1+t*t)
            if label == "atomic":
                exact = atom.weights@exact
            for method, value, bound in estimate(obs, bank):
                diff = float(np.max(abs(value-exact)))
                if diff > bound+2.e-13:
                    raise ArithmeticError("Kernel test failed")
                yield dict(case=label, frequencies=n, method=method, max_diff=diff, bound=bound)


def measured(root, folder, code, nu, bank, sources):
    c = json.loads((folder/"run.json").read_text())["settings"]
    setup = c["settings"]
    if not (c["nu"] == nu and setup["model"] == MODELS[code] and setup["length"] == 6 and
            setup["gamma"] == 1. and setup["beta"] == BETA and c["enforce"]):
        raise ValueError("Mismatched CT setup")
    origin = Path(c["axis"])/f"nu_{nu:+.4f}.npz"
    if c["axis_hash"] != digest(origin):
        raise ValueError("Wrong IPT start")
    inputs = [origin, folder/"run.json", folder/"steps.csv", folder/"frozen.npz"]
    inputs.extend(folder/f"step_{i:03d}.npz" for i in range(c["steps"], c["steps"]+c["verify"]))
    sources.update({str(f): digest(f) for f in inputs})
    r, fits, vectors = heldout(folder, root/"qmc")
    g = vectors["green"]
    if g.shape != (c["verify"], c["frequencies"]):
        raise ValueError("Unexpected number of independent tests or frequencies")
    if abs(g.mean(axis=0)[0]-complex(r["g0_re"], r["g0_im"])) > 2.e-14:
        raise ArithmeticError("Frozen samples do not reproduce reported Green function")
    p = setup["parameters"]
    vf, vc = 8*r["n"]-4, nu-(8*r["n"]-4)
    mu = r["mu_c"]+p["w"]*vf+p["v"]*vc
    if abs(mu-r["mu_f"]-p["w"]*vc-r["dhartree"]) > 1.e-10:
        raise ArithmeticError("Hartree convention inconsistent")
    methods = estimate(g, bank)
    values, bias = methods[0][1:]
    row = dict(verified=r["verified"], nfreq=c["frequencies"], ntest=c["verify"], seed=c["seed"],
               mu_c=r["mu_c"], mu_f=r["mu_f"], mu=mu, vf=vf, vc=vc, nf=r["n"], pair=r["pair"],
               margin=r["margin_pooled"], minus_im=-r["g0_im"], midpoint=values.mean(),
               se_nf=r["se_n"], se_pair=r["se_pair"], se_midpoint=se(values),
               se_minus_im=r["se_g0_im"], bound=bias, charge=r["dcharge"], hartree=r["dhartree"],
               bath=r["mean_delta_max"], green=r["mean_green_max"], nproj=r["dnf_proj"],
               delta_lattice=r["charge_lat"], min_bath=r["min_bath"], order=r["order"])
    for name, u, b in methods[1:]:
        row.update({name: u.mean(), "se_"+name: se(u), "delta_"+name: np.mean(u-values),
                    "se_delta_"+name: se(u-values), "bound_"+name: b,
                    "within_"+name: abs(np.mean(u-values)) <= bias+b+3*se(u-values)})
    row.update(projected=fits[0]["mid_projected"], lattice=fits[0]["mid_lattice"],
               variation=np.ptp([v["mid_lattice"] for v in fits]), dm_order=fits[0]["dorder"],
               minus_im_lat=-vectors["gf"][0].imag, se_order=r["se_order"],
               midpoint_c=midpoint(vectors["gc"], BETA, 8, 16)[0])
    return row, fits, vectors


def ipt(root, code, size, branch):
    path = root/f"third_axis{size}"/(code+"_"+branch)
    cfg = json.loads((path/"run.json").read_text())["settings"]
    p, lat, h = configuration(MODELS[code], 6, root/"qmc")
    if not (cfg["source_sha256"] == h and cfg["size"] == (512, 1024)[size] and cfg["beta"] == BETA):
        raise ValueError("Axis fingerprint differs")
    for r in read(path/"axis.csv"):
        t = {k: float(r[j]) for k, j in OBS.items()}
        t["minus_im"] *= -1
        nu = float(r["nu"])
        with np.load(path/f"nu_{nu:+.4f}.npz", allow_pickle=False) as z:
            h = t["mu_f"]-7*p.u*float(z["vf"])/8
            g, c = lat.green(z["z"]+h-z["sigma"], z["z"]+t["mu_c"]+1j)
        value = midpoint(g, BETA, 8, 16)[0]
        if abs(value-t["midpoint"]) > 1.e-7 or abs(g[0].imag+t["minus_im"]) > 1.e-9:
            raise ArithmeticError("IPT time and frequency estimates differ")
        yield dict(axis=size, code=code, start=branch, nu=nu, **t, margin=float(r["margin"]),
                   vf=8*t["nf"]-4, midpoint_c=midpoint(c, BETA, 8, 16)[0], euler=value)


def changes(rows, keys):
    groups = defaultdict(dict)
    for r in rows:
        if r["start"] == "low":
            groups[tuple(r[k] for k in keys)][r["nu"]] = r
    for key, obs in groups.items():
        if not set(LOW) <= set(obs):
            continue
        for nu in sorted(LOW)[:-1]:
            a, b = obs[nu], obs[round(nu+.1, 1)]
            d = {k: b[k]-a[k] for k in (*MEASURES, "vf")}
            err = np.hypot(b.get("se_midpoint", 0.), a.get("se_midpoint", 0.))
            tol = 3*err+a.get("bound", 0.)+b.get("bound", 0.)
            yield dict(zip(keys, key), left=nu, right=b["nu"], **d, f_share=d["vf"]/.1,
                       bound_midpoint=tol, resolved=abs(d["midpoint"]) > tol,
                       checked=a.get("verified", True) and b.get("verified", True))


def compare(rows, exact):
    sources = {(r["axis"], r["code"], r["start"]): r for r in exact if r["nu"] == CENTRAL}
    for r in rows:
        if r["nu"] != CENTRAL:
            continue
        near = [sources[r["axis"], r["code"], k] for k in ("low", "high")]
        for k in MEASURES:
            a, b = (t[k] for t in near)
            low, high = abs(r[k]-a), abs(r[k]-b)
            eps = .5 if k == "mu_c" else 0.
            yield dict(series=r["series"], code=r["code"], start=r["start"], verified=r["verified"],
                       key=k, ct=r[k], low=a, high=b, err_low=low, err_high=high,
                       nearest="low" if high-low > eps else "high" if low-high > eps else "unclear")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--codes", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--series", nargs="+", default=["third_ct", "third_deep"])
    parser.add_argument("--incomplete", action="store_true", help="Check only available completed states")
    args = parser.parse_args()
    sources, missing, rows, fits, exact, fields, used = {}, [], [], [], [], {}, set()
    bank = kernels()
    tests = list(controls(bank))
    for code in args.codes:
        for branch in ("low", "high"):
            for index in (0, 1):
                exact.extend(ipt(args.root, code, index, branch))
            for series in args.series:
                path = args.root/series/(code+"_"+branch)
                for nu in LOW if branch == "low" and series == "third_ct" else [CENTRAL]:
                    folder = path/f"{nu:+.4f}"
                    if not (folder/"steps.csv").is_file():
                        missing.append(str(folder))
                        if not args.incomplete:
                            raise ValueError(f"Incomplete scan {folder}")
                        continue
                    cfg = json.loads((folder/"run.json").read_text())["settings"]
                    if cfg["seed"] in used:
                        raise ValueError("Reused seed")
                    used.add(cfg["seed"])
                    info, checks, data = measured(args.root, folder, code, nu, bank, sources)
                    tag = dict(series=series, axis=int(cfg["settings"]["size"] == 1024), code=code,
                               start=branch, nu=nu)
                    rows.append(dict(**tag, **info))
                    fits.extend(dict(batch=series, **s) for s in checks)
                    fields[f"{series}_{code}_{branch}_{nu:.1f}"] = data["green"]
                    print(*tag.values(), info["verified"], *(round(info[k], 7)
                          for k in ["mu_c", "nf", "midpoint", "se_midpoint", "lp"]), flush=True)
    prepare(args.out, inputs=sources, missing=missing, codes=args.codes, grid=[512, 1024],
            width=1., beta=BETA, T=11.6, L=6, seed=None, series=args.series)
    for file, data in [("states", rows), ("ipt", exact), ("projections", fits), ("controls", tests),
                       ("nearest", list(compare(rows, exact))),
                       ("changes", list(changes(rows, ["series", "code"]))),
                       ("ipt_changes", list(changes(exact, ["axis", "code"])))]:
        if data:
            write_csv(args.out/(file+".csv"), data)
    np.savez_compressed(args.out/"observations.npz", **fields)
    json_dump(args.out/"digest.json", {s.name: digest(s) for s in sorted(args.out.iterdir())})


if __name__ == "__main__":
    main()
