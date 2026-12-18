"""Matched tests of peak pinning, filling resets and width on actual, IPT and QMC spectra."""
import argparse
from pathlib import Path

import numpy as np

from cascade_science.cascade_signal import compare
from cascade_science.landmarks import Landmarks, RULES
from cascade_science.periodic_spectra import normalized
from science_ipt_impact import fetch
from science_ipt_observable_bank import ENERGY, NU
from science_ipt_qmc_data import checked, finish, read_stm, record
from science_ipt_qmc_predict import crippa
from science_ipt_runs import CONTROL
from science_ipt_stm_predict import SETTINGS, sampling, state_bank
from science_ipt_tunnel_transfer import observed
from science_ipt_weights import write_csv

IDX = np.arange(2, 38)
X = NU[IDX]
KEYS = ["pin_"+k for k in RULES]+["reset", "j_position", "step", "low", "widest", "narrowest", "span"]


def analyze(out, meta, result, ok, k, fwhm, ref=None):
    a = result.region(k, ok, fwhm)
    row = dict(**meta, k=k, **a)
    b = ref.region(k, ok, fwhm) if ref is not None else {}
    for key in KEYS+["amplitude", "transport", "central"]:
        v = b.get(key)
        row["ref_"+key] = v
        row["diff_"+key] = None if a[key] is None or v is None else a[key]-v
    out.append(row)


def profiles(args, sources):
    names, _, paths, atlas = fetch(args.banks)
    sources.update(atlas)
    cfg = checked(args.qmc, sources)
    opt = SETTINGS["main"]
    w, fwhm = opt.energy, cfg["fwhm"]
    cases, scores = [], []
    test = {}
    for setting in ("main", "oh35"):
        for k, d in observed(X, SETTINGS[setting], read_stm(sources)).items():
            if setting == "oh35" and not k.startswith("oh"):
                continue
            test[setting+"_"+k] = Landmarks.measure(X, w, d)
    reference = {}
    for group in (1, 2, 3):
        for axis in (["nominal"] if group == 1 else ["nominal", "integral"]):
            q = crippa(args.qmc, opt, group, axis)
            for side in "eh":
                key = f"qmc{group}_{axis}_{side}"
                y = q[side][IDX]
                f = Landmarks.measure(X, w, y)
                available = f.valid & ~q["g"+side][IDX]
                reference[key] = (y, f, available)
    for name, f in test.items():
        for k in range(1, 4):
            analyze(cases, dict(name=name, level="measured", signal="stm", mask="raw", ref=""),
                    f, f.valid, k, fwhm)
    for name, (_, f, reliable) in reference.items():
        for mode, use in [("full", f.valid), ("small_gap", reliable)]:
            for k in range(1, 4):
                analyze(cases, dict(name=name, level="qmc", signal="fc", mask=mode, ref=""),
                        f, use, k, fwhm)
    transfer, _ = sampling(ENERGY, opt, oh=False)
    main = "qmc2_nominal_e"
    for level in args.levels:
        data, verified, margin, present = state_bank(paths[level], IDX)
        ipt = data@transfer.T
        for i, name in enumerate(names):
            for signal, weight in [("fc", 1.), ("f", 0.), ("mix", .1)]:
                if signal != "fc" and name != CONTROL:
                    continue
                y = ipt[i, :, 0]+weight*ipt[i, :, 1]
                f = Landmarks.measure(X, w, y)
                if not np.array_equal(present[i], f.valid):
                    raise ValueError("Mismatch in data support")
                for label in (list(reference) if name == CONTROL and signal == "fc" else [main]):
                    target, ref, reliable = reference[label]
                    base = dict(name=name, level=level, signal=signal, ref=label)
                    for mask, use in [("full", f.valid & ref.valid), ("checked", verified[i] & reliable),
                                      ("pair", verified[i] & reliable & (margin[i] >= -1.e-5))]:
                        for k in range(1, 4):
                            analyze(cases, dict(**base, mask=mask), f, use, k, fwhm, ref)
                    if name != CONTROL and signal != "fc":
                        continue
                if signal == "fc" and f.valid.all():
                    for label, (target, ref, reliable) in reference.items():
                        if not ref.valid.all():
                            continue
                        model = normalized(y, w)
                        truth = normalized(target, w)
                        dx = model-truth
                        q = compare(f.features, ref.features)
                        scores.append(dict(name=name, level=level, ref=label,
                                           valid=int((verified[i] & reliable).sum()),
                                           fwhm=fwhm, w1=q["transport"].mean(),
                                           width=q["width"].mean(), shape=np.sqrt(np.sum(dx*dx)/len(dx)),
                                           steps=np.sqrt(np.sum(np.diff(dx, axis=0)**2)/(len(dx)-1))))
        print(level, len(cases), len(scores), flush=True)
    return fwhm, cases, scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--banks", nargs="+", type=Path, default=[Path("outputs/instruments")])
    ap.add_argument("--qmc", type=Path, default=Path("outputs/qmc_bank"))
    ap.add_argument("--levels", nargs="+", default=["cpu", "fp64", "hybrid", "half", "quarter",
                                                        "eighth", "reduced", "sixteenth", "narrow"])
    args = ap.parse_args()
    src = {}
    fwhm, cases, scores = profiles(args, src)
    record(args.out, src, fwhm=fwhm, levels=args.levels, filling=X.tolist(),
           rules=RULES, grid=SETTINGS["main"].energy.tolist(), control=CONTROL,
           bracket=.16, compared=KEYS, qmc=str(args.qmc))
    write_csv(args.out/"regions.csv", cases)
    write_csv(args.out/"search.csv", scores)
    finish(args.out)


if __name__ == "__main__":
    main()
