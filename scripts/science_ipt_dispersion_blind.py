"""Compare within-cell spectral pattern shifts on the same verified pairs."""

import argparse
import hashlib
import json
import os
from itertools import product
from pathlib import Path
import platform

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

from cascade_science.fit import measured_normalized


MODELS = ("th1.06_xi10_eps6", "th1.06_w0.7_xi10_eps8", "th1.06_xi10_eps8")
LEVELS = ("cpu", "quarter", "eighth", "narrow")
PANELS = {
    "wong_low": ("wong2020/fig1c_low_res.npz", 0.7, 9.48),
    "wong_high": ("wong2020/fig1c_high_res.npz", 0.7, 9.48),
    "oh": ("oh2021/fig1c.npz", 3.5, 12.12),
}
DE = 0.25
ENERGY = np.arange(-37, 37 + DE, DE)
FILLING = np.arange(-38, 39)
SLOPES = np.arange(-40, 41)
ZERO = int(np.flatnonzero(SLOPES == 0)[0])
SETTINGS = {"main": (3, 8, 24), "stress": (2, 7, 22)}
SEED = 45216


def filtered(values):
    return gaussian_filter1d(values, 1.25 / DE, axis=-1) - gaussian_filter1d(
        values, 4 / DE, axis=-1
    )


def measured(path, cnp, scale):
    with np.load(path, allow_pickle=False) as handle:
        gate = (handle["gate"] - cnp) / scale
        energy = handle["bias"]
        raw = handle["didv"].T
        sampled = interp1d(energy, raw, axis=1)(ENERGY)
        panels = {"raw": sampled}
        if "current" in handle.files:
            current = interp1d(energy, handle["current"].T, axis=1)(ENERGY)
            normal = measured_normalized({"current": current, "didv": sampled}, ENERGY)
            # Bridge the zero-bias gap before smoothing. Trial shifts can sample
            # this interpolated region at the inside edge of the energy window.
            for row in normal:
                valid = np.isfinite(row)
                if valid.sum() < 2:
                    raise ValueError(f"Too little usable current in {path}")
                row[~valid] = np.interp(ENERGY[~valid], ENERGY[valid], row[valid])
            panels["normal"] = normal
    return {
        key: filtered(interp1d(gate, values, axis=0, bounds_error=False)(FILLING / 10))
        for key, values in panels.items()
    }


def predicted(path):
    with np.load(path, allow_pickle=False) as handle:
        if float(handle["T"]) != 11.6:
            raise ValueError(f"Wrong state temperature in {path}")
        energy = handle["w"]
        first = np.searchsorted(energy, ENERGY[0])
        energy_slice = slice(first, first + len(ENERGY))
        if not np.array_equal(energy[energy_slice], ENERGY):
            raise ValueError(f"Incompatible energy grid in {path}")
        filling = np.rint(handle["nu"] * 10).astype(int)
        if not np.array_equal(filling, np.arange(39)):
            raise ValueError(f"Incompatible filling grid in {path}")
        values = handle["p6"][:, :, energy_slice]
        verified = handle["verified"]
        if not np.isfinite(values[verified]).all():
            raise ValueError(f"Nonfinite values in verified rows of {path}")
        values[~verified] = np.nan
    # Reverse both axes, preserving the slope against increasing signed filling.
    reflected = values[:0:-1, :, ::-1]
    return filtered(np.concatenate((reflected, values), axis=0))


def choose_models(bank):
    missing = [name for name in MODELS if not (bank / "cpu" / f"{name}.npz").is_file()]
    if not missing:
        return MODELS
    if missing != [MODELS[-1]]:
        raise FileNotFoundError(f"Missing fixed models: {missing}")
    nearby = (bank / "cpu").glob("th1.06_xi10_eps*.npz")
    eps = [int(path.stem.rsplit("eps", 1)[1]) for path in nearby if path.stem not in MODELS]
    if not eps:
        raise FileNotFoundError("No permissible replacement for the third model")
    closest = min(eps, key=lambda e: (abs(e - 8), e))
    return MODELS[:-1] + (f"th1.06_xi10_eps{closest}",)


def pair_design(filling_sign, gap):
    pairs = {}
    for cell in (1, 2, 3):
        magnitude = np.arange(10 * cell + 1, min(10 * cell + 10, 39))
        indices = np.sort(filling_sign * magnitude) - FILLING[0]
        pairs[cell] = list(zip(indices[:-gap], indices[gap:], strict=True))
    return pairs


def available(design, *maps):
    usable = np.logical_and.reduce([np.isfinite(values).all(axis=1) for values in maps])
    return {
        cell: [(left, right) for left, right in pairs if usable[left] and usable[right]]
        for cell, pairs in design.items()
    }


def estimate(values, pairs, energy_sign, settings, include_curves=True):
    gap, lo, hi = settings
    mid = ENERGY[(energy_sign * ENERGY >= lo) & (energy_sign * ENERGY <= hi)]
    half = SLOPES[:, None] * gap / 20
    left_pts, right_pts = mid - half, mid + half
    cells = {}
    for cell, cell_pairs in pairs.items():
        correlations = []
        for left, right in cell_pairs:
            a = np.interp(left_pts, ENERGY, values[left])
            b = np.interp(right_pts, ENERGY, values[right])
            a -= a.mean(axis=1, keepdims=True)
            b -= b.mean(axis=1, keepdims=True)
            norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            if norm.min() > 0:
                correlations.append(np.sum(a * b, axis=1) / norm)
        if len(correlations) >= 2:
            cells[cell] = np.mean(correlations, axis=0)
    result = {
        "pairs": {cell: [[int(FILLING[i]), int(FILLING[j])] for i, j in entries]
                  for cell, entries in pairs.items()},
        "cell_slopes": {cell: int(SLOPES[np.argmax(curve)]) for cell, curve in cells.items()},
        "slope": None,
        "detect": False,
    }
    if len(cells) != 3:
        return result
    curves = np.asarray(list(cells.values()))
    mean = curves.mean(axis=0)
    peak = int(np.argmax(mean))
    slope = int(SLOPES[peak])
    gain = float(mean[peak] - mean[ZERO])
    opposite_gain = float(mean[peak] - mean[SLOPES * np.sign(slope) <= 0].max())
    near = SLOPES[mean >= mean[peak] - 0.03].tolist()
    consensus = sum(
        np.sign(local) == np.sign(slope) and abs(local) >= 5
        for local in result["cell_slopes"].values()
    )
    null = [
        float(np.mean([curve[::sign] for curve, sign in zip(curves, signs, strict=True)],
                      axis=0).max() - mean[ZERO])
        for signs in product((1, -1), repeat=3)
    ]
    result.update(
        slope=slope, rho=float(mean[peak]), rho_zero=float(mean[ZERO]),
        gain=gain, opposite_gain=opposite_gain, near=near, consensus=int(consensus),
        flip_null=null, flip_tail=sum(delta >= gain - 1e-12 for delta in null) / len(null),
        detect=bool(5 <= abs(slope) < 40 and gain >= 0.05
                    and opposite_gain >= 0.03 and consensus >= 2),
    )
    if include_curves:
        result.update(curve=mean.tolist(), cell_curves={k: c.tolist() for k, c in cells.items()})
    return result


def score_pairings(maps, coordinated=False):
    scores = {}
    for filling_sign, energy_sign in product((-1, 1), repeat=2):
        quadrant = f"{filling_sign:+d},{energy_sign:+d}"
        scores[quadrant] = {}
        for key, settings in SETTINGS.items():
            design = pair_design(filling_sign, settings[0])
            # The high-resolution Wong scan does not cover the positive quadrants.
            present = {name: values for name, values in maps.items()
                       if not name.startswith("wong_high/") or filling_sign < 0}
            common = available(design, *present.values()) if coordinated else None
            scores[quadrant][key] = {
                name: estimate(values, common if coordinated else available(design, values),
                               energy_sign, settings)
                for name, values in present.items()
            }
    return scores


def controls():
    rng = np.random.default_rng(SEED)
    results = {}
    phase = (FILLING % 10)[:, None] / 10 - 0.5
    energy = ENERGY[None, :]

    def ridge(center, width):
        return np.exp(-0.5 * ((energy - center) / width) ** 2)

    for name, slope in (("stationary", 0), ("transfer", 0),
                        ("forward", 18), ("reverse", -18)):
        if name == "transfer":
            fraction = np.clip(0.5 + 1.15 * phase, 0, 1)
            signal = (1 - fraction) * ridge(12.5, 3.3) + fraction * ridge(19.5, 3.3)
        else:
            signal = ridge(16 + slope * phase, 3.3)
        trials = []
        for _ in range(32):
            noise = 0.07 * rng.normal(size=signal.shape)
            scale = rng.uniform(0.75, 1.25, size=(len(phase), 1))
            background = (0.006 + 0.012 * phase) * energy + 0.3
            maps = filtered(background + scale * signal + noise)
            checks = [
                estimate(maps, available(pair_design(1, spec[0]), maps), 1, spec, False)
                for spec in SETTINGS.values()
            ]
            trials.append(checks)
        results[name] = {
            "truth": slope,
            "detections": [sum(t[i]["detect"] for t in trials) for i in range(len(SETTINGS))],
            "recovered": sum(
                all(result["detect"] and abs(result["slope"] - slope) <= 5 for result in checks)
                and abs(checks[0]["slope"] - checks[1]["slope"]) <= 5 for checks in trials
            ),
            "trials": trials,
        }
    return results


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New output directory")
    parser.add_argument("--bank", type=Path, default=Path("outputs/instruments"))
    args = parser.parse_args()
    data = Path(os.environ["CASCADE_HUNTERS_DATA"]) / "experiment"
    paths = {}
    measurements = {}
    for name, (filename, cnp, scale) in PANELS.items():
        path = data / filename
        paths[name] = path
        for mode, values in measured(path, cnp, scale).items():
            measurements[f"{name}/{mode}"] = values
    models = choose_models(args.bank)
    predictions = {level: {} for level in LEVELS}
    for level in LEVELS:
        for name in models:
            path = args.bank / level / f"{name}.npz"
            if not path.is_file():
                continue
            paths[f"{level}/{name}"] = path
            for channel, values in zip(("f", "c"), predicted(path).transpose(1, 0, 2), strict=True):
                predictions[level][f"{name}/{channel}"] = values

    report = {
        "revision": os.environ["STUDY_REVISION"],
        "host": platform.uname()._asdict(),
        "script_sha256": sha256(Path(__file__)),
        "inputs": {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()},
        "models": models,
        "seed": SEED,
        "slope_grid": SLOPES.tolist(),
        "measurements": score_pairings(measurements),
        "controls": controls(),
        "models_native": {level: score_pairings(maps) for level, maps in predictions.items()},
        "models_common_level": {
            level: score_pairings(measurements | maps, coordinated=True)
            for level, maps in predictions.items() if len(maps) == len(models) * 2
        },
        "models_common_mesh": {
            name: score_pairings(measurements | {
                f"{level}/{key}": values for level, maps in predictions.items()
                for key, values in maps.items() if key.startswith(name + "/")
            }, coordinated=True)
            for name in models
        },
        "models_pairwise": {
            f"{level}/{name}": score_pairings(measurements | {
                key: values for key, values in maps.items() if key.startswith(name + "/")
            }, coordinated=True)
            for level, maps in predictions.items() for name in models if name + "/f" in maps
        },
    }
    args.out.mkdir()
    with (args.out / "dispersion.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(args.out / "dispersion.json")


if __name__ == "__main__":
    main()
