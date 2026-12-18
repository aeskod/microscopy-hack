"""Blocked local-tunneling fits and a symmetry lower bound invariant to affine calibration."""
import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from cascade_science.tunneling import common_shape, cone_fit, fixed, shape
from science_ipt_benchmarks import rms
from science_ipt_ctcheck import read
from science_ipt_runs import data_path, digest, prepare
from science_ipt_stm import PANEL
from science_ipt_weights import write_csv

HIGH = "experiment/wong2020/fig1c_high_res.npz"
MODES = ("fixed", "incoherent", "coherent", "free")


def sampler(name):
    with np.load(data_path()/name) as f:
        return RegularGridInterpolator((f["gate"], f["bias"]), f["didv"].T, bounds_error=True)


def splits(mask):
    indices = np.arange(len(mask))
    for j, block in enumerate(np.split(indices, 5)):
        use = mask & ((indices < block[0]-1) | (indices > block[-1]+1))
        test = block[mask[block]]
        if len(test):
            if use.sum() < 6:
                raise ArithmeticError("Insufficient training coverage")
            yield j, use, test


def score(x, y, mask, mode, profile):
    fitted = np.full_like(y, np.nan)
    baseline = fitted.copy()
    train_loss = []
    gaps = []
    rows = []
    for j, train, test in splits(mask):
        trial = cone_fit(x[train], y[train], mode, profile)
        fitted[test] = trial.predict(x[test])
        baseline[test] = y[train].mean(axis=0)
        train_loss.append(trial.ratio)
        gaps.append(trial.relative_gap)
        rows.append(dict(block=j, train=int(train.sum()), test=len(test), train_ratio=trial.ratio,
                         gap=trial.relative_gap, rmse=rms(fitted[test]-y[test]),
                         baseline=rms(baseline[test]-y[test]),
                         **{f"w{k}": v for k, v in enumerate(trial.weights)}))
    if not (np.isfinite(fitted[mask]).all() and np.isfinite(baseline[mask]).all()):
        raise ArithmeticError("No prediction on held-out controls")
    loss, ref = rms(fitted[mask]-y[mask]), rms(baseline[mask]-y[mask])
    optimistic = cone_fit(x[mask], y[mask], mode, profile)
    match = rms(optimistic.predict(x[mask])-y[mask])
    entry = dict(gates=int(mask.sum()), blocks=len(rows), rmse=loss, baseline=ref, skill=1-(loss/ref)**2,
                 wins=sum(t["rmse"] < t["baseline"] for t in rows), worst_gap=max(gaps+[optimistic.relative_gap]),
                 full_fit=match, fit_ratio=optimistic.ratio, train_mean=np.mean(train_loss),
                 **{f"w{k}": v for k, v in enumerate(optimistic.weights)})
    return entry, rows, fitted


def symmetry(signals, nlow, nhigh):
    v = np.arange(-35, 36)
    gate = signals["gate"]
    common = signals["ok_cpu"] & signals["ok_fp64"]
    idx = np.searchsorted(signals["energy"], v)
    if not np.array_equal(signals["energy"][idx], v):
        raise ValueError("Wrong shape grid")
    calibration, points, models = [], [], []
    for cnp in (.7, .2, 1.2):
        for zero in (0., -1., 1.):
            pos = nlow((gate[:, None], v+zero))
            neg = nlow(((2*cnp-gate)[:, None], -v+zero))
            high = nhigh(((2*cnp-gate)[:, None], -v+zero))
            for name, left, right in [("mirror_low", pos, neg), ("mirror_high", pos, high),
                                      ("repeat", neg, high), ("unmirrored", pos, neg[:, ::-1])]:
                row = dict(cnp=cnp, shift=zero, comparison=name)
                corr = (shape(left)*shape(right)).sum(axis=1)
                floor = common_shape(left, right)
                for j in range(len(gate)):
                    points.append(dict(**row, gate=gate[j], r=corr[j], lower_squared=floor[j],
                                       unscaled=rms(left[j]-right[j])/2))
                for group, mask in [("all", np.ones(len(gate), bool)), ("paired", common)]:
                    calibration.append(dict(**row, group=group, gates=int(mask.sum()),
                                             mean_r=corr[mask].mean(), median_r=np.median(corr[mask]),
                                             negative=int((corr[mask] < 0).sum()), lower=np.sqrt(floor[mask].mean()),
                                             common_gain_min=rms((left-right)[mask])/2))
            if cnp == .7 and not zero:
                for name in ("cpu", "fp64", "refined"):
                    pred = shape(signals["curve_"+name][:, idx] @ fixed())
                    for group, mask in [("all", np.ones(len(gate), bool)), ("verified", signals["ok_"+name]),
                                        ("paired", common & signals["ok_"+name])]:
                        for other, hole in [("low", neg), ("high", high)]:
                            a = np.linalg.norm((pred-shape(pos))[mask], axis=1)
                            b = np.linalg.norm((pred-shape(hole))[mask], axis=1)
                            gap = common_shape(pos, hole)[mask]
                            if np.min((a*a+b*b)/2-gap) < -1.e-11:
                                raise ArithmeticError("Universal lower bound violated")
                            models.append(dict(group=group, model=name, holes=other, gates=int(mask.sum()),
                                               electrons=rms(a), hole=rms(b), both=rms(np.r_[a, b]),
                                               lower=np.sqrt(gap.mean())))
    return calibration, points, models


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    a = ap.parse_args()
    file = a.root/"channels/signals.npz"
    primary = a.root/"filter/metrics.csv"
    repeated = a.root/"filter_retry/metrics.csv"
    stm = a.root/"stm6/scores.csv"
    hashes = {str(p): digest(p) for p in (file, primary, repeated, stm, data_path()/PANEL, data_path()/HIGH)}
    with np.load(file) as f:
        signals = {k: f[k] for k in f.files}
    gate, bias = signals["gate"], signals["bias"]
    low, high = sampler(PANEL), sampler(HIGH)
    observed = low((gate[:, None], bias))
    target = observed @ signals["weights"]
    j = np.searchsorted(signals["energy"], bias)
    paired = signals["ok_cpu"] & signals["ok_fp64"] & signals["ok_ct_primary"]
    risk, folds, held = [], [], dict(bias=bias, gate=gate, target=target, observed=observed)
    for k in sorted(signals):
        if not k.startswith(("zero_", "curve_")):
            continue
        signal, name = k.split("_", 1)
        spectrum = signal == "curve"
        y = observed if spectrum else target
        x = signals[k][:, j] if spectrum else signals[k]
        valid = signals["ok_"+name]
        masks = {"all": np.ones(len(gate), bool), "verified": valid, "paired": paired & valid}
        for selection, mask in masks.items():
            if selection == "verified" and mask.all():
                continue
            for profile in ((False, True) if spectrum else (False,)):
                scores = []
                for mode in MODES:
                    key = dict(signal=signal, series=name, subset=selection, profile=profile, mode=mode)
                    metrics, blocks, fitted = score(x, y, mask, mode, profile)
                    scores.append(metrics["full_fit"])
                    risk.append(dict(**key, **metrics))
                    folds.extend(dict(**key, **b) for b in blocks)
                    if selection == "all":
                        held[f"{k}_{int(profile)}_{mode}"] = fitted
                    if mode == "fixed" and selection == "all" and not profile:
                        label = dict(cpu="wong6stock/cpu", fp64="wong6stock/fp64", refined="wong6/fp64",
                                     ct_primary="ct_lattice", ct_retry="ct_lattice").get(name, name)
                        if spectrum:
                            row, = [r for r in read(stm) if r["model"] == label and r["trial"] == "nominal"
                                    and r["group"] == "unfiltered"]
                            value = float(row["absolute"])
                        else:
                            path = repeated if name == "ct_retry" else primary
                            row, = [r for r in read(path) if r["name"] == label and r["group"] == "all"
                                    and float(r["c"]) == .1 and float(r["height"]) == .13]
                            value = float(row["rmse"])
                        if abs(metrics["rmse"]-value) > 1.e-7:
                            raise ArithmeticError(f"Scalar control changes at {k}, {value}, {metrics['rmse']}")
                if max(np.diff(scores)) > 1.e-7:
                    raise ArithmeticError("Training loss increased for a larger model")
        print(k, max(r["worst_gap"] for r in risk), flush=True)
    calibration, points, shapes = symmetry(signals, low, high)
    prepare(a.out, inputs=hashes, seed=None, calibration=[.7, .2, 1.2], shifts=[0., -1., 1.])
    for label, table in [("scores", risk), ("folds", folds), ("calibration", calibration),
                         ("pairs", points), ("shapes", shapes)]:
        write_csv(a.out/(label+".csv"), table)
    np.savez_compressed(a.out/"heldout.npz", **held)


if __name__ == "__main__":
    main()
