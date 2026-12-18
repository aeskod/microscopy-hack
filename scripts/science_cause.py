"""Wong Device A: test setpoint scaling, spectral context and residual shape."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shlex
import sys
import time

import numpy as np
import scipy

from cascade_science.cause import (Fit, centered, folds, oracle_fit, outer_slope,
                                   shape_agreement, summarize)
from cascade_science.experiment import NU, BIAS
from cascade_science.fit import wong_on_grid
from cascade_science.forward import hypotheses, load_theory
from cascade_science.setpoint import templates

WINDOWS = dict(pos=(45, 70), neg=(-70, -45), near=(45, 55), far=(64, 70))
IPT = {"raw": "raw", "set100": "set100", "set75": "set75",
       "pos_ipt": "raw", "neg_ipt": "raw", "gate_ipt": "raw", "gate2_pos_ipt": "raw"}


def backgrounds(current, v, nu, seed):
    slopes = {k: outer_slope(current, v, *pair) for k, pair in WINDOWS.items()}
    if not all(np.isfinite(g).all() for g in slopes.values()):
        raise ValueError("Missing current readings")
    z = np.ones((nu.size, 1))
    design = {"constant": None, "mean_shape": z, "gate": np.c_[z, nu],
              "gate2": np.c_[z, nu, nu**2], "scale_only": slopes["pos"][:, None],
              "permuted": np.c_[z, np.random.default_rng(seed).permutation(slopes["pos"])]}
    design.update({name: np.c_[z, g] for name, g in slopes.items()})
    design["gate2_pos"] = np.c_[design["gate2"], slopes["pos"]]
    return design, slopes


def predict(y, design, batches):
    # Fold boundaries are fixed before seeing the responses. The final, all-row
    # fit only reproduces the previous baseline and is never used for prediction.
    blocks = list(folds(NU))
    backgrounds_cv = [{k: Fit(y, tr, d) for k, d in design.items()} for tr, _ in blocks]
    searches = [{k: Fit(y, tr, design.get(k.removesuffix("_ipt"))) for k in IPT}
                for tr, _ in blocks]
    full = {k: Fit(y, np.ones(NU.size, bool)) for k in ("raw", "set100", "set75")}
    best = np.inf
    sides = {"hole": NU <= -0.3, "electron": NU >= 0.3}
    side_results = {}
    for j, batch in enumerate(batches):
        for name, xs in batch.items():
            x = np.asarray(xs, dtype=np.float64)
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite templates")
            full[name].update(x, j)
            for group in searches:
                for key, fit in group.items():
                    if IPT[key] == name:
                        fit.update(x, j)
            if name == "raw":
                index, loss, pred = oracle_fit(x, y)
                if loss < best:
                    best, oracle, chosen = loss, pred, (j, index)
                    contrast = shape_agreement(y, x[index], NU)
                for side, mask in sides.items():
                    target = y[mask]
                    idx, sse, _ = oracle_fit(x[:, mask], target)
                    if side not in side_results or sse < side_results[side]["sse"]:
                        side_results[side] = dict(
                            selection=(j, idx), sse=sse, rmse=np.sqrt(sse/target.size),
                            shape_r2=1-sse/np.sum(centered(target)**2))
        if j % 64 == 0:
            print(f"Profile {j}", flush=True)

    predictions = {k: np.full_like(y, np.nan) for k in [*design, *IPT, "interpolate"]}
    checks = []
    for fold, ((train, test), background, search) in enumerate(zip(blocks, backgrounds_cv, searches)):
        for name, fit in {**background, **search, "interpolate": None}.items():
            if fit is None:
                forecast = np.column_stack([np.interp(NU, NU[train], col) for col in y[train].T])
            else:
                forecast = fit.prediction if name in search else fit.base
            predictions[name][test] = forecast[test]
            profile, model, gain = (fit and fit.index) or (None, None, None)
            err = y[test] - forecast[test]
            checks.append(dict(fold=fold, abs_nu_min=abs(NU[test]).min(),
                               abs_nu_max=abs(NU[test]).max(), n_train=train.sum(),
                               n_test=test.sum(), method=name, profile=profile,
                               model=model, gain=gain, rmse=np.sqrt(np.mean(err**2))))
    if not all(np.isfinite(x).all() for x in predictions.values()):
        raise ValueError("Incomplete held-out predictions")
    assessed = {k: summarize(y, x, NU, BIAS) for k, x in predictions.items()}
    apparent = {}
    for k, fit in full.items():
        apparent[k] = dict(selection=fit.index, **summarize(y, fit.prediction, NU, BIAS))
    apparent["oracle"] = dict(selection=chosen, contrast=contrast, **summarize(y, oracle, NU, BIAS))
    apparent["separate_oracles"] = side_results
    return predictions, oracle, checks, assessed, apparent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--power", type=int, choices=range(2, 11), default=9)
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()
    root = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
    out = args.output
    if not root.is_absolute() or not root.is_dir() or out.resolve().is_relative_to(root.resolve()):
        parser.error("Provide an absolute data directory and a separate new output path")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    theory = load_theory(root, energy_limit=140)
    wong = root / "experiment/wong2020/fig1c_low_res.npz"
    v = np.arange(-70., 71.)
    with np.load(wong, allow_pickle=False) as source:
        observed = wong_on_grid(source, NU, v)
    y = observed["didv"][:, abs(v) <= 36]
    design, slopes = backgrounds(observed["current"], v, NU, args.seed + 1)
    settings = hypotheses(args.power, args.seed)
    batches = (templates(theory, NU, h) for h in settings)
    predictions, oracle, checks, scores, apparent = predict(y, design, batches)
    np.savez_compressed(out / "predictions.npz", nu=NU, bias=BIAS, observed=y,
                        oracle=oracle, **predictions, **{"I_" + k: x for k, x in slopes.items()})
    with (out / "folds.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=checks[0].keys())
        writer.writeheader()
        writer.writerows(checks)
    sources = Path(__file__).resolve().parents[1] / "src/cascade_science"
    files = [Path(__file__)] + [sources / (k + ".py") for k in
                                ("cause", "setpoint", "experiment", "fit", "forward")]
    inputs = [wong, *theory.files]
    report = dict(command=shlex.join([sys.executable, *sys.argv]), seed=args.seed,
                  profiles=len(settings), models=[p.name for p in theory.points],
                  current_windows_mv=WINDOWS, time_s=time.monotonic()-start,
                  platform=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__,
                  source_sha256={f.name: digest(f) for f in files},
                  data_sha256={str(f.relative_to(root)): digest(f) for f in inputs},
                  column_level_variance_fraction=1-centered(y).var()/y.var(),
                  proxy_corr={k: np.corrcoef(y.mean(1), x)[0, 1] for k, x in slopes.items()},
                  held_out=scores, in_sample=apparent)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("Elapsed:", round(report["time_s"], 1))
    for k, s in scores.items():
        print(k, "RMSE", round(s["rmse"], 4), "shape R2", round(s["shape_r2"], 4))


if __name__ == "__main__":
    main()
