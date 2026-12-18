"""Exploratory model selection on training blocks only, using the official unmirrored atlas."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from science_ipt_benchmarks import GRID, ZHANG, rms
from science_ipt_runs import data_path, digest, prepare, json_dump
from science_ipt_stm import PANEL, instrument, kernel
from science_ipt_weights import write_csv


def templates(files, gate, bias):
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            prm = json.loads(str(z["params_json"]))
            nu = z["nu"].round(1)
            w = z["w"]
            # Only use entries with both neighbours, no gaps under any evaluation pixel.
            index = np.searchsorted(nu, GRID)
            index = np.minimum(index, len(nu)-1)
            use = nu[index] == GRID
            if not use[:33].all():
                continue
            signal = np.array([z["A_f"][index], z["A_c"][index]], float)
        maps = fftconvolve(signal, kernel(w[1]-w[0])[None, None, :], mode="same", axes=2)
        for r in (0., .1, .3, 1., None):
            for correction in (False, True):
                selected = maps if r is not None else maps[::-1]
                x, valid = instrument(w, selected, use, gate, bias, r=r or 0., feedback=correction)
                if not valid.all():
                    raise ValueError("Unexpected interpolation")
                yield dict(name=f.stem, theta=prm["point"]["theta"], component="c" if r is None else "f+rc",
                           r=r, feedback=correction), x


def thermodynamics(files):
    with np.load(data_path()/ZHANG, allow_pickle=False) as obs:
        j = np.argmin(abs(obs["T_K"]-11.6))
        y = np.interp(GRID, obs["nu"], obs["mu_meV"][j])
        y -= y[0]
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            p = json.loads(str(z["params_json"]))["thf"]
            nu = z["nu"]
            if not np.isin(GRID, nu.round(1)).all():
                continue
            vf = 8*z["n_f"].astype(float)-4
            x = z["mu"]-p["WAV"]*vf-p["V"]*(nu-vf)
            x = x[np.searchsorted(nu.round(1), GRID)]
            x -= x[0]
        yield dict(model=f.stem, theta=p["THETA"], rmse=rms(x-y), delta=rms(np.diff(x-y))), x, y


def fit(signals, y, train, subtract):
    axis = 1 if subtract else (1, 2)
    a, b = signals[:, train], y[None, train]
    u = a.mean(axis=axis, keepdims=True)
    v = b.mean(axis=axis, keepdims=True)
    da, db = a-u, b-v
    d = (da*da).sum(axis=(1, 2))
    gain = np.maximum(0., (da*db).sum(axis=(1, 2))/d)
    return v + gain[:, None, None]*(signals-u), gain


def transfer(files):
    with np.load(data_path()/PANEL, allow_pickle=False) as z:
        gate, bias = z["gate"], z["bias"]
        ix, iy = (gate >= 2) & (gate <= 31), abs(bias) <= 36
        y = z["didv"].T[ix][:, iy].astype(float)
    meta, signals = zip(*templates(files, gate[ix], bias[iy]))
    signals = np.array(signals)
    indices = np.arange(len(y))
    masks = dict(fixed=np.array([r["r"] == .1 and not r["feedback"] for r in meta]),
                 near=np.array([abs(r["theta"]-1.06) < .020001 for r in meta]),
                 all=np.ones(len(meta), bool))
    rows, folds, held = [], [], {}
    for adjusted in (False, True):
        for j, test in enumerate(np.split(indices, 5)):
            train = (indices < test[0]-1) | (indices > test[-1]+1)
            pred, gain = fit(signals, y, train, adjusted)
            loss = ((pred[:, train]-y[train])**2).mean(axis=(1, 2))
            for label, mask in masks.items():
                selected = np.argmin(np.where(mask, loss, np.inf))
                key = f"{label}_{'delta' if adjusted else 'full'}"
                held.setdefault(key, np.zeros_like(y))[test] = pred[selected, test]
                folds.append(dict(series=key, block=j, **meta[selected], fit=np.sqrt(loss[selected]),
                                  gain=gain[selected], test=rms(pred[selected, test]-y[test])))
            held.setdefault("profile", np.zeros_like(y))[test] = y[train].mean(axis=0)
            held.setdefault("constant", np.zeros_like(y))[test] = y[train].mean()
            # Simple competitor using nearest available gates on each side.
            for row in test:
                held.setdefault("interpolate", np.zeros_like(y))[row] = [
                    np.interp(row, indices[train], line) for line in y[train].T]
    for key, v in held.items():
        rows.append(dict(series=key, count=len(meta), rmse=rms(v-y),
                         skill=1-(rms(v-y)/rms(held["profile"]-y))**2))
    return rows, folds, sorted({r["name"] for r in meta})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    files = sorted((data_path() / "theory/ipt").glob("*.npz"))
    sources = {str(k.relative_to(data_path())): digest(k) for k in files+[data_path()/PANEL, data_path()/ZHANG]}
    prepare(a.out, inputs=sources, seed=None)
    table, folds, retained = transfer(files)
    write_csv(a.out/"gates.csv", table)
    write_csv(a.out/"gate_folds.csv", folds)
    meta, x, y = zip(*thermodynamics(files))
    x, y = np.array(x), y[0]
    mu_rows = []
    for tag, group in [("all", np.ones(len(meta), bool)), ("near", np.array([
            abs(r["theta"]-1.06) < .020001 for r in meta]))]:
        result = np.zeros_like(y)
        chosen = []
        ix = np.arange(len(y))
        for test in np.array_split(ix, 5):
            train = (ix < test[0]-1) | (ix > test[-1]+1)
            loss = np.mean((x[:, train]-y[train])**2, axis=1)
            best = np.argmin(np.where(group, loss, np.inf))
            chosen.append(meta[best]["model"])
            result[test] = x[best, test]
        mu_rows.append(dict(pool=tag, count=int(group.sum()), selected=chosen, rmse=rms(result-y),
                            best_in_sample=min(r["rmse"] for r, use in zip(meta, group) if use)))
    write_csv(a.out/"mu.csv", list(meta))
    json_dump(a.out/"selection.json", dict(stm=retained, mu=mu_rows))


if __name__ == "__main__":
    main()
