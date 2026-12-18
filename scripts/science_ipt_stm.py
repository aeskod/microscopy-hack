"""Wong A, Fig. 1c, low resolution. Compare held-out gate sweeps on identical pixels."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import fftconvolve

from science_ipt_benchmarks import GRID, rms
from science_ipt_runs import CONTROL, KB, data_path, digest, prepare
from science_ipt_weights import write_csv

PANEL = "experiment/wong2020/fig1c_low_res.npz"
FRESH = ["cpu", "fp64", "mixed", "accelerated"]
EXTRA = {"medium": "medium_fine", "resolved": "resolved_fine", "eta_low": "eta_low",
         "large_k": "large_k", "wong6": "wong6_fine"}
TRIALS = {"nominal": {}, "cnp_left": dict(cnp=.2), "cnp_right": dict(cnp=1.2),
          "shift_left": dict(de=-1.), "shift_right": dict(de=1.), "f_only": dict(r=0.),
          "more_c": dict(r=.3), "tip_minus": dict(tip=-.003), "tip_plus": dict(tip=.003),
          "gate_short": dict(scale=.97), "gate_long": dict(scale=1.03),
          "setpoint": dict(feedback=True), "reverse": dict(sign=-1)}


def kernel(step, temp=6., rms_mv=1., nodes=64):
    """Thermal derivative averaged against the exact first harmonic using Gauss-Chebyshev II."""
    length = int(np.ceil((24*temp*KB + np.sqrt(2)*rms_mv)/step))
    w = np.arange(-length, length+1)*step
    angle = np.arange(1, nodes+1)*np.pi/(nodes+1)
    energy = w[:, None] - np.sqrt(2)*rms_mv*np.cos(angle)
    v = np.cosh(energy/(2*temp*KB))**-2 @ np.sin(angle)**2
    return v / v.sum()


def spectra(a, inputs):
    ref = data_path()/"theory/ipt"/(CONTROL+".npz")
    inputs[CONTROL] = digest(ref)
    with np.load(ref, allow_pickle=False) as f:
        original = str(f["params_json"])
        if not np.allclose(f["nu"], GRID, rtol=0, atol=.0001):
            raise ValueError("Missing reference points")
        yield "archive", f["w"], np.array([f["A_f"], f["A_c"]], float), np.ones(len(GRID), bool)
    jobs = [(k, "control", k, "control") for k in FRESH]
    jobs.extend((k, k, "fp64", v) for k, v in EXTRA.items())
    for name, tag, mode, checked in jobs:
        source = a.replay/checked/(mode+".csv")
        inputs[str(source)] = digest(source)
        with source.open() as f:
            mask = {round(float(r["nu"]), 1): r["verified"] == "True" for r in csv.DictReader(f)}
        rows, w = [], None
        for nu in GRID:
            file = a.runs / tag / mode / f"nu_{nu:+.2f}.npz"
            inputs[str(file)] = digest(file)
            with np.load(file, allow_pickle=False) as z:
                if (str(z["params_json"]) != original or abs(float(z["nu"])-nu) >= 1e-4 or
                        not bool(z["converged"]) or z["terms"].tolist() != ["lmf"] or
                        not np.isclose(float(z["T"]), 6. if tag == "wong6" else 11.6)):
                    raise ValueError(f"Incompatible source {file}")
                if w is not None and not np.array_equal(w, z["w"]):
                    raise ValueError("Energy grid mismatch")
                w = z["w"]
                g = -z["Gloc"].imag/np.pi
                rows.append([g[:, 8:].sum(axis=1), g[:, :8].sum(axis=1)])
        yield name, w, np.stack(rows, axis=1), np.array([mask[x] for x in GRID])


def instrument(w, maps, mask, gates, bias, cnp=.7, r=.1, de=0., scale=1., tip=0., sign=1, feedback=False):
    signal = maps[0] + r*maps[1]
    if feedback:
        use = (w >= -100) & (w <= 0)
        signal /= np.trapezoid(signal[:, use], w[use], axis=1)[:, None]
    nu = scale*(gates[:, None]-cnp)/9.48+tip*bias[None, :]
    result = RegularGridInterpolator((GRID, w), signal)((nu, sign*bias[None, :]+de))
    left = np.searchsorted(GRID, nu)-1
    if np.any(left < 0) or np.any(left >= len(GRID)-1):
        raise ValueError("Extrapolation in filling")
    return result, (mask[left] & mask[left+1]).all(axis=1)


def predict(x, y, valid):
    indices = np.arange(len(y))
    out = {key: np.full(y.shape, np.nan) for key in ("absolute", "profile", "constant", "adjusted")}
    blocks = []
    for j, test in enumerate(np.split(indices, 5)):
        train = valid & ((indices < test[0]-1) | (indices > test[-1]+1))
        test = test[valid[test]]
        if not len(test):
            continue
        if train.sum() < 3:
            raise ValueError("Insufficient training data")
        a, b = x[train], y[train]
        out["constant"][test] = b.mean()
        out["profile"][test] = b.mean(axis=0)
        for key, axis in (("absolute", None), ("adjusted", 0)):
            dx, dy = a-a.mean(axis=axis), b-b.mean(axis=axis)
            slope = max(0., np.vdot(dx, dy) / np.vdot(dx, dx))
            out[key][test] = b.mean(axis=axis)+slope*(x[test]-a.mean(axis=axis))
        blocks.append(dict(block=j, count=len(test), **{k: rms(v[test]-y[test]) for k, v in out.items()}))
    if not valid.any():
        raise ValueError("Empty comparison")
    scores = {k: rms(v[valid]-y[valid]) for k, v in out.items()}
    scores.update(skill=1-(scores["absolute"]/scores["profile"])**2,
                  adjusted_skill=1-(scores["adjusted"]/scores["profile"])**2,
                  wins=sum(b["absolute"] < b["profile"] for b in blocks), blocks=len(blocks))
    return scores, blocks, out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--runs", type=Path, default=Path("outputs/runs"))
    p.add_argument("--replay", type=Path, default=Path("outputs/replay"))
    a = p.parse_args()
    path = data_path()/PANEL
    inputs = {PANEL: digest(path)}
    with np.load(path, allow_pickle=False) as z:
        gate, bias = z["gate"], z["bias"]
        ix, iy = (gate >= 2) & (gate <= 31), abs(bias) <= 36
        y = z["didv"].T[ix][:, iy].astype(float)
        gate, bias = gate[ix], bias[iy]
    if not np.array_equal(gate, np.arange(2, 32)) or not np.isfinite(y).all():
        raise ValueError("Check Wong A grid")
    data = {trial: {} for trial in TRIALS}
    for name, w, signal, mask in spectra(a, inputs):
        blur = kernel(w[1]-w[0])
        maps = fftconvolve(signal, blur[None, None, :], mode="same", axes=2)
        for trial, opts in TRIALS.items():
            data[trial][name] = instrument(w, maps, mask, gate, bias, **opts)
    prepare(a.out, source=inputs, trials=TRIALS, gate=gate.tolist(), bias=bias.tolist())
    scores, folds, pairwise, predictions = [], [], [], {}
    for trial, group in data.items():
        common = np.logical_and.reduce([group[k][1] for k in FRESH])
        for name, (x, ok) in group.items():
            selections = {"all": np.ones(len(y), bool)}
            if name in FRESH or name == "archive":
                selections["common"] = common
            if name != "archive":
                selections["verified"] = ok
            for label, selection in selections.items():
                metrics, blocks, held = predict(x, y, selection)
                tag = dict(trial=trial, model=name, sample=label)
                scores.append(dict(**tag, gates=int(selection.sum()), pixels=int(selection.sum()*len(bias)),
                                   **metrics))
                folds.extend(dict(**tag, **record) for record in blocks)
                if label == "all" and trial == "nominal":
                    predictions[name] = held["absolute"]
        for name in FRESH:
            a1, _ = group[name]
            for other in ["archive", "cpu", "resolved"]:
                if name != other:
                    a2, _ = group[other]
                    pairwise.append(dict(trial=trial, model=name, other=other,
                                         relative=rms(a1-a2)/rms(a2)))
    write_csv(a.out/"stm.csv", scores)
    write_csv(a.out/"folds.csv", folds)
    write_csv(a.out/"pairwise.csv", pairwise)
    np.savez_compressed(a.out/"predictions.npz", gate=gate, bias=bias, **predictions)


if __name__ == "__main__":
    main()
