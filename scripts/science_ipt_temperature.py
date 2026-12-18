"""Temperature transfer against Zhang Fig. 2c with a separate sensitivity check using Fig. 2b."""
import argparse
import json
from pathlib import Path

import numpy as np

from science_ipt_benchmarks import GRID, curve, rms
from science_ipt_ctcheck import read
from science_ipt_runs import CANDIDATE, CONTROL, KB, SCREEN, digest, prepare
from science_ipt_weights import write_csv


MODELS = {"control": (CONTROL, "warm"), "screen": (SCREEN, "warm_screen"),
          "candidate": (CANDIDATE, "warm_candidate")}
LABELS = (11.46, 40.8)
SOURCES = ("fig2c", "fig2b")


def scores(x, y, use):
    index = np.arange(len(GRID))
    linear = np.zeros_like(GRID)
    augmented = np.zeros_like(GRID)
    # Learned offsets exactly cancel any common shift, including subtraction
    # of a reference gate that belongs to a held-out test block.
    flat, fixed, affine, extra = [np.zeros_like(GRID) for _ in range(4)]
    for test in np.array_split(index, 5):
        train = use & ((index < test[0]-1) | (index > test[-1]+1))
        g = GRID[train]
        if g@g == 0:
            raise ValueError("Cannot learn trend")
        linear[test] = GRID[test]*(g@y[train])/(g@g)
        augmented[test] = x[test]+GRID[test]*(g@(y-x)[train])/(g@g)
        a = np.column_stack([np.ones(len(g)), g])
        if np.linalg.matrix_rank(a) != 2:
            raise ValueError("Insufficient training data for an intercept and slope")
        b = np.column_stack([np.ones(len(test)), GRID[test]])
        flat[test] = y[train].mean()
        fixed[test] = x[test]+(y-x)[train].mean()
        affine[test] = b @ np.linalg.lstsq(a, y[train], rcond=None)[0]
        extra[test] = x[test]+b @ np.linalg.lstsq(a, (y-x)[train], rcond=None)[0]
    consecutive = use[1:] & use[:-1]
    dx = np.diff(x)[consecutive]
    dy = np.diff(y)[consecutive]
    def error(diff):
        return rms(diff[use])
    return dict(n=int(use.sum()), rmse=error(x-y), max_error=max(abs((x-y)[use])),
                bias=np.mean((x-y)[use]), zero=error(y), linear_cv=error(linear-y),
                plus_linear_cv=error(augmented-y), skill_zero=1-(error(x-y)/error(y))**2,
                flat_cv=error(flat-y), offset_cv=error(fixed-y), affine_cv=error(affine-y),
                plus_affine_cv=error(extra-y),
                edges=int(consecutive.sum()), error_dmu=rms(dx-dy), flat_dmu=rms(dy),
                slope_sign=int(sum(dx*dy > 0)))


def thermodynamic(delta, temp_low, temp_high):
    """Dimensionless T-averaged entropy contrast, only interpretable for a consistent mu."""
    return -np.trapezoid(delta, GRID[:len(delta)])/(KB*(temp_high-temp_low))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--stock", type=Path, help="Alternative parent of replay/ for all additional runs")
    ap.add_argument("--methods", nargs="+", choices=["axis", "ct", "cpu", "fp64", "mixed", "accelerated"],
                    default=["axis", "ct", "cpu", "fp64", "mixed", "accelerated"])
    a = ap.parse_args()
    tab = a.root/"zhang_source/curves.csv"
    inputs = {str(tab): digest(tab)}
    actual = read(tab)
    data, temps = {}, {}
    for source in SOURCES:
        for t in LABELS:
            rows = [r for r in actual if float(r["T"]) == t]
            if [float(r["nu"]) for r in rows] != GRID.tolist():
                raise ValueError("Unexpected Fig. 2 grid")
            data[source, t] = np.array([float(r[source]) for r in rows])
            temps[source, t] = t if source == "fig2c" else float(rows[0]["nearest_K"])

    def predictions(folder, model, temp):
        replay_root = a.stock if a.stock is not None and folder != "control" else a.root

        def settings(name):
            base = replay_root if name == "replay" else a.root
            meta = base/name/folder/"run.json"
            inputs[str(meta)] = digest(meta)
            return json.loads(meta.read_text())["settings"]
        cfg = settings("axis2")
        if (abs(1/(KB*cfg["beta"])-temp) > 1.e-8 or cfg["model"] != model
                or cfg["length"] != 6 or cfg["gamma"] != 1):
            raise ValueError("Different parameters")
        pars = cfg["parameters"]
        result = {}
        for mode in a.methods:
            if mode == "axis":
                path = a.root/"axis2"/folder/"axis.csv"
            elif mode == "ct":
                path = a.root/"scans"/folder/"scan.csv"
                if settings("scans")["inputs"] != inputs[str(a.root/"axis2"/folder/"run.json")]:
                    raise ValueError("Different CT starting lattice")
            else:
                path = replay_root/"replay"/folder/(mode+".csv")
                saved = settings("replay")["parameters"]
                if saved["model"] != model or abs(saved["T"]-temp) > 1.e-8 or saved["dw"] != .25:
                    raise ValueError("Wrong replay inputs")
            inputs[str(path)] = digest(path)
            result[mode] = curve(path, pars["v"], pars["w"])
        return result

    metrics, points, areas = [], [], []
    for variant, (model, hot) in MODELS.items():
        cold = predictions(variant, model, 11.6)
        warm = predictions(hot, model, 40.8)
        for convention in ["mu_c", "Vnu"]:
            for case in ["cold", "warm", "delta"]:
                fields = "mu" if convention == "mu_c" else "mu_alt"
                available, checked, curves = {}, {}, {}
                for mode in a.methods:
                    x, y = getattr(cold[mode], fields), getattr(warm[mode], fields)
                    lo, hi = cold[mode].ok, warm[mode].ok
                    v = {"cold": x, "warm": y, "delta": y-x}[case]
                    curves[mode] = v-v[0]
                    available[mode] = np.isfinite(curves[mode])
                    checked[mode] = available[mode] & {"cold": lo, "warm": hi, "delta": lo & hi}[case]
                common = np.logical_and.reduce(list(checked.values()))
                for mode in a.methods:
                    x = curves[mode]
                    key = dict(variant=variant, mode=mode, convention=convention, case=case)
                    for j in range(len(GRID)):
                        obs = {}
                        for source in SOURCES:
                            l, h = (data[source, t][j] for t in LABELS)
                            obs[source] = {"cold": l, "warm": h, "delta": h-l}[case]
                        points.append(dict(**key, nu=GRID[j], mu=x[j], verified=checked[mode][j],
                                           common=common[j], **obs))
                    for source in SOURCES:
                        l, h = (data[source, t] for t in LABELS)
                        y = {"cold": l, "warm": h, "delta": h-l}[case]
                        for group, use in (("all", available[mode]), ("verified", checked[mode]),
                                           ("common", common)):
                            if use.sum() >= 8 and use[0]:
                                metrics.append(dict(**key, source=source, group=group, **scores(x, y, use)))
                        if case == "delta":
                            for high in [1., 2., 3., 3.8]:
                                active = GRID <= high
                                if not available[mode][active].all():
                                    continue
                                t0, t1 = [temps[source, t] for t in LABELS]
                                areas.append(dict(**key, source=source, end=high, low=t0, high=t1,
                                                  verified=checked[mode][active].all(),
                                                  estimate=thermodynamic(x[active], 11.6, 40.8),
                                                  observed=thermodynamic(y[active], t0, t1)))
    prepare(a.out, hashes=inputs, models=MODELS, methods=a.methods, rng=None, labels=LABELS,
            temperatures=[11.6, 40.8], block_sizes=[8, 8, 8, 8, 7], guard=1)
    write_csv(a.out/"metrics.csv", metrics)
    write_csv(a.out/"points.csv", points)
    write_csv(a.out/"areas.csv", areas)
    for r in metrics:
        if r["source"] == "fig2c" and r["convention"] == "mu_c" and r["group"] == "all":
            print(r["variant"], r["case"], r["mode"], r["n"],
                  *(round(r[k], 5) for k in ("rmse", "linear_cv", "zero", "plus_linear_cv")))


if __name__ == "__main__":
    main()
