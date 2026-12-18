"""Joint diagnostics on the same released model/filling keys. Never count missing points as passes."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from science_ipt_ctcheck import read
from science_ipt_runs import CONTROL, digest, json_dump, prepare
from science_ipt_weights import write_csv


def key(row):
    return row["model"], float(row["nu"])


def keyed(rows):
    data = {key(r): r for r in rows}
    if len(data) != len(rows):
        raise ValueError("Duplicate series key")
    return data


def neg(r):
    return float(r["margin"]) < -1e-5


def quant(seq):
    x = np.array(list(seq))
    if not len(x) or not np.all(np.isfinite(x)):
        raise ValueError("Empty or nonfinite series")
    return np.quantile(x, [0., .5, .95, .99, 1.]).tolist()


def describe(group, series):
    return {k: quant(abs(float(r[k])) for r in group) for k in series}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--cuda", default="cuda2")
    ap.add_argument("--witness", default="atlas_rational2")
    a = ap.parse_args()
    inputs = {}

    def load(name):
        file = a.root/name
        inputs[str(file)] = digest(file)
        return read(file)

    w = keyed(load("weights/weights.csv"))
    inv = keyed(load("inverse/inverse.csv"))
    cal = load(f"inverse/{CONTROL}/calibration.csv")
    cert = keyed(load("certificate2/certificate.csv"))
    directions = ("atlas_forward", "atlas_reverse")
    theory = [keyed(load(k+"/atlas.csv")) for k in directions]
    proofs = load(a.witness+"/witnesses.csv")
    witnesses = [keyed([r for r in proofs if r["series"] == name]) for name in directions]
    if not all(set(f) == set(r) for f, r in zip(theory, witnesses, strict=True)):
        raise ValueError("Incomplete rational checks")
    fail = [{k for k, entry in data.items() if entry["reason"]} for data in witnesses]
    gpu = load(a.cuda+"/replay.csv")
    modes = ("fp64", "mixed", "accelerated")
    engines = {m: keyed([r for r in gpu if r["mode"] == m and r["released"] == "True"]) for m in modes}
    if not (len(w) == 3444 and set(cert) == set(w) and set(inv) <= set(w)
            and all(set(data) <= set(w) for data in [*theory, *engines.values()])):
        raise ValueError("Check model keys and input snapshot")
    prepare(a.out, inputs=inputs, quantiles=[0., .5, .95, .99, 1.], rng=None, negative_cut=-1.e-5)
    matched = set(w) & set(theory[0]) & set(theory[1])
    ambiguity = {k for k in matched if abs(float(theory[0][k]["mu"])-float(theory[1][k]["mu"])) > .01}
    double = fail[0] & fail[1]
    real_bad = {k for k, r in cert.items() if r["mass_fail_100"] == "True"
                or float(r["slack_100"]) < -1e-8 or float(r["moment_slack_100"]) < -1.e-5}
    atlas = dict(released=len(w), both=len(matched), either=len(set(theory[0]) | set(theory[1])),
                 disagreement_mu_001=len(ambiguity), max_mu_gap=max(abs(float(theory[0][k]["mu"])-
                 float(theory[1][k]["mu"])) for k in matched), maps=len({k[0] for k in ambiguity}),
                 both_excluded=len(double), both_negative_maps=len({k[0] for k in double}),
                 any_excluded=len(fail[0] | fail[1]), both_with_archive=len(double & real_bad),
                 real_conditional=len(real_bad), common_filling_counts=dict(Counter(k[1] for k in double)))
    for i, series in enumerate(theory):
        atlas[directions[i]] = dict(total=len(series), negative=sum(neg(r) for r in series.values()),
                                   rational=len(fail[i]), checks=describe(series.values(),
                                   ["replay_ds", "replay_dvf", "charge_error", "n0_error"]))
    common = set.intersection(*[{k for k, v in series.items() if v["verified"] == "True"}
                               for series in engines.values()])
    like = set.intersection(*[{k for k, v in series.items() if v["verified"] == "True" and neg(v)}
                             for series in engines.values()])
    atlas.update(all_gpu_verified=len(common), all_gpu_negative=len(like),
                 all_gpu_and_both=len(like & double), all_gpu_both_and_archive=len(like & double & real_bad))
    for name, series in engines.items():
        good = {k for k, r in series.items() if r["verified"] == "True"}
        active = [series[k] for k in good]
        close = {k for k in good if max(float(series[k][q]) for q in ("af_delta", "ac_delta")) <= .05}
        summary = dict(total=len(series), declared=sum(r["declared"] == "True" for r in series.values()),
                       valid=sum(r["valid"] == "True" for r in series.values()), verified=len(active),
                       negative=sum(neg(r) for r in active), common_negative=sum(neg(series[k]) for k in common),
                       neg_in_rational=sum(neg(series[k]) for k in double & good),
                       near=len(close), negative_near=sum(neg(series[k]) for k in close),
                       verified_but_excessive=sum(abs(float(r["weight"])-1) > .01 for r in active),
                       raw_acausal=sum(float(r["s_im_max"]) > 1.e-10 for r in active))
        summary["verified_stats"] = describe(active, ["af_delta", "ac_delta", "reference_green",
                                                       "pair_error", "density_error", "s_im_max"])
        atlas[name] = summary
    calibration = describe(cal, ["vc_error", "f_test", "c_test", "d_attained"])
    inverse = describe(inv.values(), ["shift_error", "f_test", "c_test", "c_train", "d_attained", "charge",
                           "dd_lower", "ds_0.125", "ds_0.25", "ds_0.5", "fp64_dmu", "fp64_dsigma",
                           "fp64_dcharge", "fp64_dn", "fp64_dD", "mixed_dmu", "mixed_dsigma",
                           "mixed_dcharge", "mixed_dn", "mixed_dD"])
    clear = {k for k, r in inv.items() if float(r["f_test"]) < 1.e-4 and float(r["c_test"]) < 1.e-4}
    failures = {k for k in clear if float(inv[k]["ds_0.25"]) >= .005 or float(inv[k]["dd_lower"]) >= .0005}
    inverse.update(count=len(inv), clear=len(clear), calibration=calibration, calibration_n=len(cal),
                   residual_fail=len(failures), negative=sum(neg(inv[k]) for k in clear),
                   negative_residual_pass=sum(neg(inv[k]) for k in clear-failures),
                   conservative_fail=sum(float(inv[k]["ds_0.25"]) > .0051 or
                                         float(inv[k]["dd_lower"]) > .00051 for k in clear))
    for mode in ("fp64", "mixed"):
        fixed = [inv[k] for k in clear if float(inv[k][mode+"_dmu"]) == 0]
        inverse[mode+"_same_mu"] = dict(count=len(fixed),
                                        **describe(fixed, [mode+"_dsigma", mode+"_dn", mode+"_dD"]))
    json_dump(a.out/"atlas.json", atlas)
    json_dump(a.out/"inverse.json", inverse)
    rows = []
    for k in sorted(w):
        row = dict(model=k[0], nu=k[1], u=w[k]["u"], theta=w[k]["theta"], real=k in real_bad,
                   weight=w[k]["wf"], both=k in matched, different=k in ambiguity,
                   common_negative=k in like)
        for i, name in enumerate(("forward", "reverse")):
            row[name+"_mu"] = theory[i].get(k, {}).get("mu")
            row[name+"_excluded"] = (k in fail[i]) if k in theory[i] else None
        for mode in modes:
            r = engines[mode].get(k, {})
            for keyname in ["verified", "af_delta", "mu", "margin"]:
                row[mode+"_"+keyname] = r.get(keyname)
        rows.append(row)
    write_csv(a.out/"joint.csv", rows)
    print("joint exclusions", atlas["all_gpu_both_and_archive"], "reconstructed", len(inv),
          "fixed-state failures", len(failures), "different sweeps", len(ambiguity))


if __name__ == "__main__":
    main()
