"""Replay the two saved Wong A Fig. 1c low fits for the local lab (mV, nS)."""

import csv
from dataclasses import asdict, fields
import os
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from cascade_science.experiment import BIAS, NU
from cascade_science.fit import affine_fit, errors
from cascade_science.forward import BOUNDS, Nuisance, load_theory, render

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs/science"


def _maps():
    with np.load(RESULTS / "wong_fits.npz", allow_pickle=False) as saved:
        if not np.array_equal(saved["nu"], NU) or not np.array_equal(saved["bias"], BIAS):
            raise ValueError("Unexpected Wong filling or bias grid")
        observed = saved["low_both_experiment"]
        best = saved["low_both_prediction"]
        high = saved["high_hole_experiment"]
        shape = (NU.size, BIAS.size)
        if (any(x.shape != shape or x.dtype.kind != "f" for x in (observed, best, high))
                or not np.array_equal(saved["low_both_mask"], np.ones(shape, dtype=bool))
                or not np.array_equal(saved["low_both_residual"], observed - best)):
            raise ValueError("Inconsistent Wong maps or fit mask")
        cuts = high[np.isin(NU, [-1.8, -1.7])]
        if not all(np.isfinite(x).all() for x in (observed, best, cuts)) or observed.std() == 0:
            raise ValueError("Invalid Wong conductance values")
        return observed, best, cuts


def _ranking(points):
    with (RESULTS / "wong_ranks.csv").open(newline="", encoding="utf-8") as src:
        rows = [row for row in csv.DictReader(src) if row["fit"] == "low_both"]
    by_name = {p.name: i for i, p in enumerate(points)}
    scores = np.array([float(row["nrmse"]) for row in rows])
    if ([int(row["rank"]) for row in rows] != list(range(1, 87))
            or {row["name"] for row in rows} != set(by_name)
            or not np.all((0 <= scores) & (scores <= 1)) or np.any(np.diff(scores) < 0)):
        raise ValueError("Invalid Wong low_both ranking")
    for row, theta in zip(rows, (1.08, 1.06)):
        point = points[by_name[row["name"]]]
        params = tuple(float(row[key]) for key in ("theta", "eps", "w0w1"))
        if params != (theta, 10, 0.7) or params != (point.theta, point.eps, point.w0w1):
            raise ValueError("Unexpected Wong candidate")
    return rows[:2], by_name


def _replay(data):
    observed, best, cuts = _maps()
    theory = load_theory(data)
    rows, indices = _ranking(theory.points)

    # Only rank 1 has a stored prediction. Replay rank 2 at its recorded settings.
    values = [float(rows[1][f.name]) for f in fields(Nuisance)]
    if not all(lo <= x <= hi for x, (lo, hi) in zip(values, BOUNDS, strict=True)):
        raise ValueError("Invalid Wong instrument settings")
    raw = render(theory, NU, BIAS, Nuisance(*values), model=indices[rows[1]["name"]])[0]
    gain, offset = affine_fit(raw.ravel(), observed.ravel())
    candidates = []
    for row, model in zip(rows, (best, gain * raw + offset), strict=True):
        error = errors(observed, model)
        if not np.isclose(error["nrmse"], float(row["nrmse"]), rtol=0, atol=1e-6):
            raise ValueError("Wong prediction and ranking disagree")
        point = theory.points[indices[row["name"]]]
        candidates.append({**asdict(point), "rank": int(row["rank"]),
                           "rmse": error["rmse"], "model": model.T.tolist()})
    return {"nu": NU.tolist(), "bias": BIAS.tolist(), "observed": observed.T.tolist(),
            "candidates": candidates, "high_cuts": cuts.tolist()}


def load_wong() -> dict:
    """Return bias-by-filling maps and high spectra at ν = −1.8, −1.7."""
    data = Path(os.environ.get("CASCADE_HUNTERS_DATA", ROOT / "data/cascade-hunters-1f0c22f"))
    if not data.is_absolute():
        raise ValueError("CASCADE_HUNTERS_DATA must be absolute")
    try:
        return _replay(data)
    except (BadZipFile, EOFError, KeyError, IndexError, TypeError, csv.Error) as exc:
        raise ValueError("Malformed local Wong inputs") from exc
