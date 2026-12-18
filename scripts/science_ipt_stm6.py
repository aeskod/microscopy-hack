"""Temperature-matched Wong A Fig. 1c. All 6 K calculations on the same gate folds."""
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from science_ipt_filter import real_maps
from science_ipt_runs import data_path, digest, prepare
from science_ipt_stm import PANEL, TRIALS, instrument, kernel, predict
from science_ipt_weights import write_csv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("outputs"))
    a = p.parse_args()
    path = data_path()/PANEL
    inputs = {PANEL: digest(path)}
    with np.load(path) as f:
        gate, bias = f["gate"], f["bias"]
        x, y = (gate >= 2) & (gate <= 31), abs(bias) <= 36
        observed = f["didv"].T[x][:, y].astype(float)
        gate, bias = gate[x], bias[y]
    if not np.array_equal(gate, np.arange(2, 32)) or not np.isfinite(observed).all():
        raise ValueError("Unexpected measurement grid")
    trials = {trial: {} for trial in TRIALS}
    for name, w, s, ok in real_maps(a.root, inputs):
        smooth = fftconvolve(s, kernel(w[1]-w[0])[None, None, :], mode="same", axes=2)
        for trial, opts in TRIALS.items():
            trials[trial][name] = instrument(w, smooth, ok, gate, bias, **opts)
    prepare(a.out, inputs=inputs, gate=gate.tolist(), bias=bias.tolist(), trials=TRIALS, seed=None)
    results, folds, coverage, heldout = [], [], [], dict(observed=observed, gate=gate, bias=bias)
    for trial, maps in trials.items():
        all_six = np.logical_and.reduce([ok for name, (_, ok) in maps.items() if name.startswith("wong6")])
        cpu = maps["wong6stock/cpu"][1]
        gpu = maps["wong6stock/fp64"][1]
        for name, (arr, ok) in maps.items():
            labels = dict(unfiltered=np.ones(len(ok), bool), verified=ok)
            if name.startswith("wong6") or name == "archive":
                labels["common"] = all_six
            if name in ("wong6stock/cpu", "wong6stock/fp64", "archive"):
                labels["pair"] = cpu & gpu
            coverage.append(dict(model=name, trial=trial, verified=int(ok.sum()),
                                 rejected=" ".join(map(str, gate[~ok])), common=int(all_six.sum()),
                                 pair=int((cpu & gpu).sum())))
            for label, valid in labels.items():
                if valid.sum() < 6:
                    continue
                stats, blocks, values = predict(arr, observed, valid)
                tag = dict(model=name, trial=trial, group=label)
                results.append(dict(**tag, count=int(valid.sum()), **stats))
                folds.extend(dict(**tag, **row) for row in blocks)
                if trial == "nominal" and label in ("unfiltered", "pair"):
                    for key, v in values.items():
                        heldout[name.replace("/", "_")+"_"+label+"_"+key] = v
    write_csv(a.out/"scores.csv", results)
    write_csv(a.out/"coverage.csv", coverage)
    write_csv(a.out/"folds.csv", folds)
    np.savez_compressed(a.out/"predictions.npz", **heldout)
    for s in results:
        if s["trial"] == "nominal" and s["model"].startswith("wong6"):
            print(s["model"], s["group"], s["count"], s["blocks"], s["wins"],
                  *(round(float(s[k]), 6) for k in ("absolute", "profile", "skill", "adjusted_skill")))


if __name__ == "__main__":
    main()
