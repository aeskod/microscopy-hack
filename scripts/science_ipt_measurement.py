"""Compare archived IPT sweeps on unchanged Wong A measurement pixels."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import fftconvolve

if __package__:
    from .gpu_validate_saved import MAP, MAPS, ROOT, reference_map, saved_point
else:
    from gpu_validate_saved import MAP, MAPS, ROOT, reference_map, saved_point


SERIES = ("cpu_saved", "gpu_fp64_saved", "gpu_mixed_scan", "gpu_accelerated_scan")
PANEL = "experiment/wong2020/fig1c_low_res.npz"
NU = np.arange(39) / 10
SETTINGS = {
    "nominal": {},
    "cnp_low": {"cnp": 0.2}, "cnp_high": {"cnp": 1.2},
    "bias_low": {"offset": -1.0}, "bias_high": {"offset": 1.0},
    "f_only": {"r": 0.0}, "more_c": {"r": 0.3},
    "reverse_bias": {"sign": -1},
    "tip_minus": {"tip": -0.003}, "tip_plus": {"tip": 0.003},
}


def instrument(dw):
    """Convolve the Fermi derivative and the first-harmonic lock-in response."""
    extent = int(np.ceil(12 / dw))
    x = np.arange(-extent, extent + 1) * dw
    kt = 0.08617333262 * 6
    thermal = np.cosh(x / (2 * kt)) ** -2
    # Integrate sqrt(peak^2-x^2) over each grid cell, including edge cells.
    peak = np.sqrt(2.0) * 1.0
    edges = np.clip(np.r_[x - dw / 2, x[-1] + dw / 2] / peak, -1, 1)
    lockin = np.diff(np.arcsin(edges) + edges * np.sqrt(1 - edges**2))
    return np.convolve(thermal / thermal.sum(), lockin / lockin.sum())


def predict(spectra, w, gate, bias, *, cnp=0.7, offset=0.0, r=0.1, sign=1, tip=0.0):
    model = RegularGridInterpolator((NU, w), spectra[0] + r * spectra[1])
    filling = ((gate - cnp) / 9.48)[:, None] + tip * bias[None, :]
    return model((filling, sign * bias[None, :] + offset))


def positive_gain(dx, dy):
    norm = np.sum(dx**2)
    return float(max(0.0, np.sum(dx * dy) / norm)) if norm else 0.0


def blocked_predictions(x, y):
    """Hold out contiguous gate blocks plus a one-column training guard band."""
    rows = np.arange(len(y))
    model, scalar, profile, adjusted = (np.empty_like(y, dtype=float) for _ in range(4))
    gains = []
    for test in np.split(rows, 5):
        train = (rows < test[0] - 1) | (rows > test[-1] + 1)
        a, b = x[train], y[train]
        gain = positive_gain(a - a.mean(), b - b.mean())
        model[test] = b.mean() + gain * (x[test] - a.mean())
        gains.append(float(gain))
        scalar[test] = b.mean()
        profile[test] = b.mean(axis=0)
        delta_gain = positive_gain(a - a.mean(axis=0), b - b.mean(axis=0))
        adjusted[test] = profile[test] + delta_gain * (x[test] - a.mean(axis=0))
    return model, scalar, profile, adjusted, gains


def score(x, y):
    pred, level, profile, adjusted, gains = blocked_predictions(x, y)

    def rmse(values):
        return float(np.mean((values - y)**2)**0.5)

    centered_x = x - x.mean(axis=1, keepdims=True)
    centered_y = y - y.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered_x, axis=1) * np.linalg.norm(centered_y, axis=1)
    corr = np.sum(centered_x * centered_y, axis=1) / norms
    return {
        "rmse_nS": rmse(pred), "null_level_nS": rmse(level), "null_profile_nS": rmse(profile),
        "adjusted_nS": rmse(adjusted), "adjusted_skill": 1 - (rmse(adjusted) / rmse(profile))**2,
        "skill_level": 1 - (rmse(pred) / rmse(level))**2,
        "skill_profile": 1 - (rmse(pred) / rmse(profile))**2,
        "median_row_correlation": float(np.median(corr)),
        "gain": gains,
        "block_rmse_nS": [float(np.mean(e**2)**0.5) for e in np.split(pred - y, 5)],
    }


def load_maps(data, saved, hashes):
    def record(path, key):
        hashes[key] = sha256(path.read_bytes()).hexdigest()
        return path

    published = reference_map(record(data / MAP, MAP), MAP)
    if not np.array_equal(list(published), NU):
        raise ValueError("Missing or unexpected filling")
    ref = published[0.]
    if (ref.params["point"] != dict(theta=1.06, eps=6, xi_nm=10, w0w1=0.8)
            or ref.T != 11.6 or not np.array_equal(ref.w, np.arange(-1200, 1201) / 4)):
        raise ValueError("Wrong published map")
    yield "published", ref.w, list(published.values())
    for name in saved:
        points = []
        for nu in NU:
            key = f"{MAPS[name]}/nu_{nu:+.2f}.npz"
            p = saved_point(record(ROOT / key, key), key)
            cfg = p.solver_settings
            if (p.params != ref.params or p.T != ref.T or not np.array_equal(p.w, ref.w)
                    or not p.converged or abs(p.nu - nu) >= 1e-4 or cfg["terms"] != ["lmf"]
                    or cfg["sample_len"] != 6 or cfg["eta"] != 0.25 or cfg["eta_s"] != 0
                    or cfg["gamma_c"] != 1 or cfg["theta"] != 1.06
                    or any(cfg[k] != ref.params["thf"][k] for k in ("U", "U2", "W1", "W3", "V", "J"))):
                raise ValueError(f"Invalid checkpoint {key}")
            points.append(p)
        yield name, ref.w, points


def run(data, saved):
    hashes = {PANEL: sha256((data / PANEL).read_bytes()).hexdigest()}
    with np.load(data / PANEL, allow_pickle=False) as obs:
        gate, bias = obs["gate"], obs["bias"]
        rows, cols = (gate >= 2) & (gate <= 31), abs(bias) <= 36
        y = obs["didv"].T[rows][:, cols]
        gate, bias = gate[rows], bias[cols]
    if not np.array_equal(gate, np.arange(2, 32)) or not np.isfinite(y).all():
        raise ValueError("Unexpected Wong gate grid or missing values")
    results = {}
    for name, w, points in load_maps(data, saved, hashes):
        spectra = np.array([[p.A_f for p in points], [p.A_c for p in points]])
        blurred = fftconvolve(spectra, instrument(w[1] - w[0])[None, None, :], axes=-1, mode="same")
        results[name] = {}
        for label, settings in SETTINGS.items():
            x = predict(blurred, w, gate, bias, **settings)
            results[name][label] = score(x, y)
            if label == "nominal":
                if name == "published":
                    baseline = x
                results[name][label]["relative_to_published"] = float(
                    np.linalg.norm(x - baseline) / np.linalg.norm(baseline))
    return {
        "args": sys.argv, "platform": platform.platform(), "python": platform.python_version(),
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "sha256": hashes, "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "gate_V": gate.tolist(), "bias_mV": bias.tolist(), "settings": SETTINGS, "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved", nargs="+", choices=SERIES, default=[])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = Path(os.getenv("CASCADE_HUNTERS_DATA", ""))
    if not data.is_absolute() or args.output.resolve().is_relative_to(data.resolve()):
        parser.error("Use an absolute CASCADE_HUNTERS_DATA and separate output")
    report = run(data, args.saved)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
