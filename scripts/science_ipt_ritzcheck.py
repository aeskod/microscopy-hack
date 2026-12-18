"""Separate the two-resolvent projection error, the closure error and the Monte Carlo error."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import f as fisher

from science_ipt_box import inputs as box_inputs
from science_ipt_ctcheck import read
from science_ipt_cthyb import describe
from science_ipt_ritz import sources
from science_ipt_runs import digest, prepare
from science_ipt_weights import write_csv


def indexed(rows, fields):
    result = {tuple(r[k] for k in fields): r for r in rows}
    if len(rows) != len(result):
        raise ValueError("Duplicate case")
    return result


def summarize(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite quantity")
    return np.median(abs(values)), np.max(abs(values))


def checks(root, full, hashes):
    cases = [(str(i/10), str(k)) for i in range(39) for k in [1, 7, 31, 127]]
    keys = [(x, k, name) for x, k in cases for name in ("bare", "local")]
    ref = root/"ritz"
    exact = indexed(read(ref/"exact.csv"), ["nu", "k"])
    oracle = indexed(read(ref/"oracle.csv"), ["nu", "k", "convention"])
    fixed = indexed(read(ref/"fixed.csv"), ["nu", "k", "convention", "start"])
    starts = ["ed", "full", "half", "high", "low"]
    if (set(cases) != exact.keys() or set(keys) != oracle.keys()
            or {(*key, s) for key in keys for s in starts} != fixed.keys()):
        raise ValueError("Incomplete set of cases, conventions, or starts")
    truth = {}
    if full:
        folder = root/"box_ritz"
        if list(box_inputs(ref)) != read(folder/"input.csv"):
            raise ValueError("Exact decimal inputs of the enclosures changed")
        truth = indexed(read(folder/"results.csv"), ["nu", "k", "convention"])
        if truth.keys() != set(keys):
            raise ValueError("Mismatched enclosures")
    manifest = json.loads((ref/"run.json").read_text())["settings"]
    origin = [s for s, _, _ in sources(root, root/"qmc", [i/10 for i in range(39)])]
    if origin != manifest["inputs"]:
        raise ValueError("THF source states changed")
    for folder in (ref, root/"ritz_ct", root/"ritz_ct2") + ((root/"box_ritz",) if full else ()):
        for file in [folder/"run.json", *folder.glob("*.csv")]:
            hashes[str(file)] = digest(file)
    records = {}
    for key in keys:
        x, k, conv = key
        bath, trial = exact[x, k], oracle[key]
        branches = [fixed[*key, s] for s in starts]
        if (set(r["root"] for r in branches) != {"0"}
                or max(float(r["residual"]) for r in branches) >= 1.e-9):
            raise ValueError("Five starts did not resolve to one numerical root")
        for metric in ("n", "pair", "c"):
            if np.ptp([float(r[metric]) for r in branches]) > 1.e-7:
                raise ArithmeticError("Root difference too large")
        q = branches[0]
        if (bath["digest"] != origin[round(float(x)*10)]["digest"] or float(bath["margin"]) < -1.e-10
                or float(bath["mass_fraction"]) > 1.00001
                or any(abs(float(bath[f])) > tol for f, tol in
                       [("norm", 1.e-10), ("first", 1.e-8), ("second", 1.e-6), ("anchor_error", 1.e-9)])):
            raise ValueError(f"Failed ED or projection check at {x} {k}")
        inside = excluded = upper = None
        if full:
            t = truth[key]
            inside, excluded = t["inside"] == "True", t["excluded"] == "True"
            if t["root"] != "0" or excluded and not inside:
                raise ValueError("Invalid proof label")
            if inside:
                upper = int(t["margin_hi_q14"])/1.e14
                if (not int(t["margin_lo_q14"])/1.e14 <= float(q["margin"]) <= upper
                        or excluded != (upper < 0.)):
                    raise ArithmeticError("FP64 closure does not agree with interval proof")
        records[key] = dict(nu=x, k=k, convention=conv, condition=float(bath["condition"]),
                            anchor=float(bath["anchor_error"]), omitted_max=float(bath["heldout"]),
                            omitted_rel=float(bath["heldout_rel"]), mass=float(bath["mass_fraction"]),
                            exact_n=float(bath["n"]), exact_D=float(bath["pair"]),
                            exact_margin=float(bath["margin"]), norm=float(bath["norm"]),
                            first=float(bath["first"]), second=float(bath["second"]),
                            oracle_error=float(trial["diff"]), oracle_dn=float(trial["dn"]),
                            oracle_dD=float(trial["dD"]), identity=float(trial["formula_error"]),
                            root_n=float(q["n"]), root_D=float(q["pair"]),
                            root_dn=float(q["error_n"]), root_dD=float(q["error_pair"]),
                            root_margin=float(q["margin"]), worst_start=max(float(r["residual"]) for r in branches),
                            inside=inside, excluded=excluded, upper=upper)

    summary = []
    for k in ("7", "1", "31", "127"):
        for name in ("bare", "local"):
            rows = [r for r in records.values() if r["k"] == k and r["convention"] == name]
            entry = dict(k=k, convention=name, total=len(rows), negative=sum(r["root_margin"] < 0 for r in rows),
                         inside=sum(r["inside"] for r in rows) if full else None,
                         excluded=sum(r["excluded"] for r in rows) if full else None)
            for field in ("anchor", "omitted_max", "omitted_rel", "mass", "identity", "condition",
                          "oracle_error", "oracle_dn", "oracle_dD", "root_dn", "root_dD",
                          "norm", "first", "second", "worst_start"):
                entry[field+"_median"], entry[field+"_max"] = summarize(np.array([r[field] for r in rows]))
            entry["exact_min_margin"] = min(r["exact_margin"] for r in rows)
            entry["root_min_margin"] = min(r["root_margin"] for r in rows)
            summary.append(entry)
            print(k, name, entry["negative"], entry["inside"], entry["excluded"],
                  *(round(entry[f], 7) for f in ("oracle_error_median", "oracle_error_max",
                                                "root_dn_median", "root_dn_max", "omitted_rel_median")))
    return list(records.values()), summary, exact


def hotelling(vectors, target):
    """One-sample Hotelling test, using one eleven-vector per independent chain."""
    n, p = vectors.shape
    if n <= p or not np.isfinite(vectors).all() or not np.isfinite(target).all():
        raise ValueError("Need more independent chains than components")
    score = vectors-target
    score = score/score.std(axis=0, ddof=1)
    corr = np.cov(score.T, ddof=1)
    spectrum = np.linalg.eigvalsh(corr)
    if spectrum[0] <= 1.e-10:
        raise ArithmeticError("Singular chain covariance")
    m = np.sqrt(n)*score.mean(axis=0)
    t2 = m @ np.linalg.solve(corr, m)
    return dict(chains=n, components=p, cond=spectrum[-1]/spectrum[0], t2=t2,
                pvalue=fisher.sf(t2*(n-p)/(p*(n-1)), p, n-p), maximum_z=max(abs(m)))


def sampling(root, exact, hashes):
    rows, joint = [], []
    fields = ["n", "D", "order"]+[f"{part}{i}" for part in ("re", "im") for i in range(4)]
    targets = [0., .9, 1.8, 2., 3.3]
    for name in ("ritz_ct", "ritz_ct2", "ritz_ct3", "ritz_ct4"):
        folder = root/name
        for f in (folder/"run.json", folder/"ct.csv", folder/"exact.csv"):
            hashes[str(f)] = digest(f)
        manifest = json.loads((folder/"run.json").read_text())["settings"]
        ct = indexed(read(folder/"ct.csv"), ["nu", "key"])
        series = []
        for j, x in enumerate(targets if name in ("ritz_ct", "ritz_ct2") else [2.]):
            ref = exact[str(x), "7"]
            if manifest["inputs"][j]["digest"] != ref["digest"]:
                raise ValueError("Different THF input states")
            file = folder/f"nu_{x:+.4f}.npz"
            hashes[str(file)] = digest(file)
            with np.load(file) as f:
                values = np.concatenate([f["samples"], f["green"].real, f["green"].imag], axis=2)
            mu, error, ratio, change, se_change = describe(values)
            reference = np.array([float(ct[str(x), key]["exact"]) for key in fields])
            joint.append(dict(series=name, nu=x, **hotelling(values.mean(axis=1), reference)))
            truth = dict(n=ref["n"], D=ref["pair"], order=ref["order"], re0=ref["green0_real"],
                         im0=ref["green0_imag"])
            for i, key in enumerate(fields):
                r = ct[str(x), key]
                target = float(r["exact"])
                if key in truth and abs(target-float(truth[key])) > 1.e-9:
                    raise ArithmeticError("Changed exact reference")
                z = (mu[i]-target)/error[i]
                if abs(z-float(r["z"])) > 1.e-8 or not np.isfinite(z):
                    raise ArithmeticError("Monte Carlo z replay failed")
                series.append(dict(series=name, nu=x, key=key, seed=r["seed"], exact=target,
                                   value=mu[i], se=error[i], z=z, split_r=ratio[i],
                                   change=change[i], se_change=se_change[i]))
        rows.extend(series)
        m = max(series, key=lambda r: abs(r["z"]))
        print(name, len(series), m["nu"], m["key"], m["z"], max(r["split_r"] for r in series))

    bias = []
    for x in targets:
        folder = root/"ct"/("control" if x == 2 else "long")
        for f in (folder/"diagnostics.json", folder/"results.csv"):
            hashes[str(f)] = digest(f)
        values = {r["key"]: r for r in read(folder/"results.csv") if float(r["case"]) == x}
        t = exact[str(x), "7"]
        if json.loads((folder/"diagnostics.json").read_text())[f"{x:.4f}"]["archive"] != t["digest"]:
            raise ValueError("Different uncompressed medium")
        entry = dict(nu=x, series=folder.name)
        for field, source in (("n", "n"), ("D", "pair"), ("re0", "green0_real"), ("im0", "green0_imag")):
            actual, uncertainty = (float(values[field][k]) for k in ("mean", "se"))
            entry.update({field+"_full": actual, field+"_se": uncertainty, field+"_ritz": float(t[source]),
                          field+"_diff": float(t[source])-actual})
        entry["G0_distance"] = np.hypot(entry["re0_diff"], entry["im0_diff"])
        bias.append(entry)
        print(x, *(round(entry[k], 7) for k in ("n_full", "n_ritz", "n_diff", "D_diff", "G0_distance")))
    return rows, bias, joint


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--no-box", action="store_true")
    a = ap.parse_args()
    hashes = {}
    records, summary, ref = checks(a.root, not a.no_box, hashes)
    ct, bias, joint = sampling(a.root, ref, hashes)
    prepare(a.out, inputs=hashes, seed=None, proofs=not a.no_box)
    for name, rows in (("records", records), ("summary", summary), ("sampling", ct), ("projection", bias),
                       ("joint", joint)):
        write_csv(a.out/(name+".csv"), rows)


if __name__ == "__main__":
    main()
