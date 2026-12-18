"""Hold out gate blocks when comparing Wong A with the repeat measurement Oh B."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import resource
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d
from scipy.signal import detrend, find_peaks


# Wong and Oh A use full-panel axes. Oh B uses Fig. 1f, rendered with its
# right ticks at y=155,430 and -18,-34 V at y=127,570 on the cropped image.
OH_B_V_PER_NU = 16 * (430 - 155) / (570 - 127)
OH_B_AT_MINUS_2 = -18 - 16 * (155 - 127) / (570 - 127)
AXES = {"wong": (0.7, 9.48), "oh_b": (OH_B_AT_MINUS_2 + 2 * OH_B_V_PER_NU, OH_B_V_PER_NU),
        "oh_a": (3.5, 12.12)}
BLOCKS = ((-3.55, -2.83), (-2.82, -2.11), (-2.10, -1.35))
NU = np.round(np.arange(-3.55, -1.34, 0.025), 6)
ENERGY = np.arange(-33.0, 33.1, 0.5)
SIDE = abs(ENERGY) >= 3
TARGET_SIGMA_MV = 1.35


@dataclass
class Scan:
    name: str
    bias: np.ndarray
    gate: np.ndarray
    didv: np.ndarray
    temperature_k: float
    vrms_mv: float
    discarded_gate_v: tuple[float, ...] = ()

    def smoothed(self, target_sigma):
        thermal_variance = np.pi**2 * (0.08617333 * self.temperature_k)**2 / 3
        modulation_variance = self.vrms_mv**2 / 2
        added = np.sqrt(max(0, target_sigma**2 - thermal_variance - modulation_variance))
        step = np.median(np.diff(self.bias))
        return gaussian_filter1d(self.didv, added / step, axis=0) if added else self.didv


def load_scan(name, path, temperature_k, vrms_mv):
    discarded = ()
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            bias, gate, didv = (data[key] for key in ("bias", "gate", "didv"))
    else:
        triples = np.loadtxt(path)
        if triples.ndim != 2 or triples.shape[1] != 3:
            raise ValueError(f"Expected (bias in volts, gate, signal) in {path}")
        bias, i = np.unique(triples[:, 0], return_inverse=True)
        gate, j = np.unique(triples[:, 1], return_inverse=True)
        counts = np.bincount(i * gate.size + j, minlength=bias.size * gate.size)
        if not np.all(counts == 1):
            raise ValueError(f"Incomplete or duplicated grid in {path}")
        didv = np.empty((bias.size, gate.size))
        didv[i, j] = triples[:, 2]
        bias = 1000 * bias
        complete = np.isfinite(didv).all(axis=0)
        if name == "b" and not complete[0] and complete[1:].all():
            # The archived scan has no samples at/above +8 mV in the final trace.
            discarded = (float(gate[0]),)
            gate, didv = gate[1:], didv[:, 1:]
    if (didv.shape != (len(bias), len(gate)) or not np.isfinite(didv).all()
            or np.any(np.diff(bias) <= 0) or np.any(np.diff(gate) <= 0)):
        raise ValueError(f"Invalid axes or spectra in {path}")
    return Scan(name, bias, gate, didv, temperature_k, vrms_mv, discarded)


def describe_axis(axis):
    return [float(axis[0]), float(axis[-1]), float(np.median(np.diff(axis))), len(axis)]


def sample(scan, bias, gates, target_sigma=TARGET_SIGMA_MV):
    smooth = scan.smoothed(target_sigma)
    by_bias = interp1d(scan.bias, smooth, axis=0, bounds_error=True)(bias)
    return interp1d(scan.gate, by_bias, axis=1, bounds_error=True)(gates).T


def shapes(rows):
    # Remove a linear energy background on the fixed full grid, then mask zero bias.
    rows = detrend(rows, axis=1, type="linear")[:, SIDE]
    rows -= rows.mean(axis=1, keepdims=True)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def gate_grid(calibration, filling):
    offset, volts_per_filling = calibration
    return offset + volts_per_filling * np.asarray(filling)


def row_correlation(x, y):
    return np.sum(x * y, axis=1)


def register(target, source, calibration, holdout):
    lo, hi = holdout
    train = (NU < lo - 0.10) | (NU > hi + 0.10)
    test = (NU >= lo) & (NU <= hi)
    # Smooth source data once and interpolate its full native gate axis for each trial.
    native = sample(source, ENERGY, source.gate)
    interpolate = interp1d(source.gate, native, axis=0, bounds_error=True)

    def compare(scale, shift):
        gates = gate_grid(calibration, NU * scale + shift)
        # The fixed evaluation rows must exist for every registration used.
        if gates[0] < source.gate[0] or gates[-1] > source.gate[-1]:
            return None
        return row_correlation(shapes(interpolate(gates)), target)

    nominal = compare(1, 0)
    half_shifts = [compare(1, shift) for shift in (-0.5, 0.5)]
    trials = []
    for scale in np.linspace(0.88, 1.12, 13):
        for shift in np.linspace(-0.24, 0.24, 25):
            value = compare(scale, shift)
            if value is not None:
                score = value[train].mean()
                trials.append((score, scale, shift, value))
    best, scale, shift, value = max(trials, key=lambda trial: trial[0])
    near = [trial for trial in trials if trial[0] >= best - 0.01]
    baseline = target[train].mean(axis=0)
    baseline /= np.linalg.norm(baseline)
    return {
        "test_filling": holdout,
        "test_rows": int(test.sum()),
        "train_rows": int(train.sum()),
        "train_r": float(best),
        "test_r": float(value[test].mean()),
        "scale": float(scale),
        "shift": float(shift),
        "near_best_scale": [float(f([a[1] for a in near])) for f in (min, max)],
        "near_best_shift": [float(f([a[2] for a in near])) for f in (min, max)],
        "near_best_test_r_range": [float(f([a[3][test].mean() for a in near])) for f in (min, max)],
        "nominal_test_r": float(nominal[test].mean()),
        "half_shifts_test_r": [float(v[test].mean()) if v is not None else None for v in half_shifts],
        "mean_target_train_shape_test_r": float((target[test] @ baseline).mean()),
    }


def zero_minima(scan, calibration, native=False):
    gate = scan.gate
    planes = scan.didv if native else scan.smoothed(TARGET_SIGMA_MV)
    zero = interp1d(scan.bias, planes, axis=0, bounds_error=True)(0)
    step = np.median(np.diff(gate))
    zero = gaussian_filter1d(zero, 0.30 / step)
    minima, traits = find_peaks(-zero, distance=max(1, 0.7 / step), prominence=0)
    results = []
    for integer in (-4, -3, -2, -1):
        expected = gate_grid(calibration, integer)
        eligible = np.flatnonzero(abs(gate[minima] - expected) <= 1.75)
        result = dict(integer=integer, expected_gate_v=float(expected))
        if eligible.size:
            best = eligible[np.argmax(traits["prominences"][eligible])]
            j = minima[best]
            left = (gate >= gate[j] - 1.4) & (gate <= gate[j] - 0.4)
            right = (gate <= gate[j] + 1.4) & (gate >= gate[j] + 0.4)
            denom = min(float(zero[left].mean()), float(zero[right].mean())) if left.any() and right.any() else 0
            result.update(gate_v=float(gate[j]), implied_filling=float((gate[j] - calibration[0]) / calibration[1]),
                          local_dip_fraction=float(1 - zero[j] / denom) if denom > 0 else None)
        results.append(result)
    return results


def ridges(rows, polarity):
    indices = np.flatnonzero(polarity * ENERGY >= 3)
    peaks = np.full(len(rows), np.nan)
    for i, row in enumerate(rows):
        part = row[indices]
        picks, traits = find_peaks(part, prominence=0.10 * np.ptp(row))
        if picks.size:
            j = traits["prominences"].argmax()
            peaks[i] = ENERGY[indices[picks[j]]]
    return peaks


def ridge_comparison(target, source):
    summary = []
    for sign in (-1, 1):
        a, b = (ridges(rows, sign) for rows in (target, source))
        for lo, hi in BLOCKS:
            keep = (NU >= lo) & (NU <= hi)
            paired = keep & np.isfinite(a) & np.isfinite(b)
            has_pair = paired.sum() >= 3
            slope_a, slope_b = (float(np.polyfit(NU[paired], v[paired], 1)[0]) if has_pair else None
                                for v in (a, b))
            summary.append({"test_filling": (lo, hi), "polarity": sign,
                            "target_peak_fraction": float(np.isfinite(a[keep]).mean()),
                            "source_peak_fraction": float(np.isfinite(b[keep]).mean()),
                            "paired_fraction": float(paired.sum() / keep.sum()),
                            "median_target_peak_mv": float(np.median(a[paired])) if has_pair else None,
                            "median_source_peak_mv": float(np.median(b[paired])) if has_pair else None,
                            "mae_mv": float(np.mean(abs(a[paired] - b[paired]))) if has_pair else None,
                            "target_slope_mv_per_filling": slope_a,
                            "source_slope_mv_per_filling": slope_b,
                            "passes": bool(has_pair and paired.sum() >= 0.5 * keep.sum()
                                           and np.mean(abs(a[paired] - b[paired])) <= 3
                                           and slope_a * slope_b > 0)})
    return summary


def compare_cuts(scan, paths):
    bias = np.arange(-9, 9.001, 0.06)
    within = abs(bias) <= 0.3
    shoulders = (abs(bias) >= 3) & (abs(bias) <= 6)
    results = []
    for path, gate in zip(paths, (-19.8, -25.6)):
        b, y = np.loadtxt(path).T
        # 1g has a finer lock-in width and bias step than 1f, both at 0.2 K.
        sigma = np.sqrt((scan.vrms_mv**2 - 0.06**2) / 2)
        cut = np.interp(bias, b, gaussian_filter1d(y, sigma / np.median(np.diff(b))))
        row = sample(scan, bias, [gate], target_sigma=0)[0]
        gain, offset = np.polyfit(cut[shoulders], row[shoulders], 1)
        fitted = gain * cut + offset
        r = float(np.corrcoef(row, cut)[0, 1])

        def contrast(v):
            return float((v[shoulders].mean() - v[within].mean()) / np.ptp(v))

        results.append({"file": path.name, "published_gate_v": gate, "pearson_r": r,
                        "gain": float(gain), "offset": float(offset),
                        "row_contrast": contrast(row), "cut_contrast": contrast(cut),
                        "rmse_over_row_span": float(np.sqrt(np.mean((fitted - row)**2)) / np.ptp(row)),
                        "passes": bool(r >= 0.9 and gain > 0 and contrast(row) * contrast(cut) > 0)})
    return results


def compare_gate_steps(scan):
    # A gate-aligned measurement step can affect the full positive-bias wing.
    smooth = scan.smoothed(TARGET_SIGMA_MV)
    steps = np.diff(smooth, axis=1)
    results = {}
    for label, lo, hi in (("negative", -33, -8), ("positive", 8, 33)):
        selected = (scan.bias >= lo) & (scan.bias <= hi)
        change = np.median(steps[selected], axis=0)
        order = np.argsort(-abs(change))[:4]
        results[label] = [{"gate_v": float((scan.gate[i] + scan.gate[i + 1]) / 2),
                           "median_signal_step": float(change[i])} for i in order]
    return results


def compare_zero_bias_shape(scan, calibration):
    # Exploratory: place the two Fig. 1g gates onto the published filling axes.
    labels = ("nominal_minus3", "nominal_minus2", "oh_cut_1", "oh_cut_2")
    fills = np.array([-3, -2, *((np.array([-19.8, -25.6]) - AXES["oh_b"][0]) / OH_B_V_PER_NU)])
    bias = np.linspace(-9, 9, 181)
    center = abs(bias) < 0.31
    shoulders = (abs(bias) >= 1.2) & (abs(bias) <= 2.8)
    results = {}
    for key, fill in zip(labels, fills):
        gate = gate_grid(calibration, fill + np.linspace(-0.15, 0.15, 13))
        result = {"nominal_gate_v": float(gate[len(gate) // 2])}
        for name, width in (("native", 0), ("equal_resolution", TARGET_SIGMA_MV)):
            y = sample(scan, bias, gate, width)
            delta = (y[:, shoulders].mean(axis=1) - y[:, center].mean(axis=1)) / np.ptp(y, axis=1)
            result[name] = [float(delta.min()), float(delta[len(delta) // 2]), float(delta.max())]
        results[key] = result
    return results


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(root, primary, code_base):
    data = root / "experiment"
    inputs = {
        "high": data / "wong2020/fig1c_high_res.npz",
        "low": data / "wong2020/fig1c_low_res.npz",
        "b": primary / "fig1f",
        "a_full": data / "oh2021/fig1c.npz",
        "a_zoom": data / "oh2021/fig1d.npz",
    }
    settings = {"high": (6, 1), "low": (6, 1), "b": (0.2, 0.2),
                "a_full": (0.25, 0.5), "a_zoom": (0.2, 0.15)}
    scans = {n: load_scan(n, p, *settings[n]) for n, p in inputs.items()}
    high, low, b, a, az = (scans[key] for key in inputs)
    cuts = [primary / f"fig1g_{n}" for n in (1, 2)]
    b_values = sample(b, ENERGY, gate_grid(AXES["oh_b"], NU))
    high_values = sample(high, ENERGY, gate_grid(AXES["wong"], NU))
    a_values = sample(a, ENERGY, gate_grid(AXES["oh_a"], NU))
    registered = {
        "same_chip": [register(shapes(b_values), high, AXES["wong"], hp) for hp in BLOCKS],
        "other_chip": [register(shapes(b_values), a, AXES["oh_a"], hp) for hp in BLOCKS],
        "wong_internal": [register(shapes(high_values), low, AXES["wong"], hp) for hp in BLOCKS],
    }
    sensitivity = []
    for factor in (0.92, 1, 1.08):
        for anchor_shift in (-0.5, 0, 0.5):
            slope = OH_B_V_PER_NU * factor
            calibration = OH_B_AT_MINUS_2 + 2 * slope + anchor_shift, slope
            alternate = sample(b, ENERGY, gate_grid(calibration, NU))
            sensitivity.append({"oh_b_volts_per_filling": slope,
                                "oh_b_minus2_v": OH_B_AT_MINUS_2 + anchor_shift,
                                "ridges": ridge_comparison(alternate, high_values)})
    return {
        "command": sys.argv, "code_sha256": digest(Path(__file__)),
        "code_base_git_head": code_base,
        "system": platform.platform(), "python": platform.python_version(),
        "axes_offset_volts_and_volts_per_filling": AXES,
        "target_bias_sigma_mv": TARGET_SIGMA_MV,
        "inputs_sha256": {str(p): digest(p) for p in [*inputs.values(), *cuts]},
        "axis_summary_bounds_step_count": {
            n: {"bias_mv": describe_axis(s.bias), "gate_v": describe_axis(s.gate),
                "discarded_gate_v": s.discarded_gate_v} for n, s in scans.items()},
        "zero_minima": {n: {"equal_resolution": zero_minima(s, calibration),
                            "native_resolution": zero_minima(s, calibration, native=True)}
                        for n, s, calibration in (("high", high, AXES["wong"]), ("low", low, AXES["wong"]),
                                                  ("b", b, AXES["oh_b"]), ("a_full", a, AXES["oh_a"]),
                                                  ("a_zoom", az, AXES["oh_a"]))},
        "preassigned_gate_registered_shapes": registered,
        "ridges_nominal": {"same_chip": ridge_comparison(b_values, high_values),
                           "other_chip": ridge_comparison(b_values, a_values),
                           "wong_internal": ridge_comparison(high_values, sample(low, ENERGY,
                                                                                  gate_grid(AXES["wong"], NU)))},
        "ridge_axis_sensitivity": sensitivity,
        "gate_aligned_steps": {key: compare_gate_steps(s) for key, s in scans.items()},
        "zero_bias_shape_exploratory": {
            key: compare_zero_bias_shape(scans[key], AXES[cal]) for key, cal in (("high", "wong"),
                  ("low", "wong"), ("b", "oh_b"), ("a_full", "oh_a"))},
        "fig1g": compare_cuts(b, cuts),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=os.environ.get("CASCADE_HUNTERS_DATA"))
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--code-base", help="Git HEAD in the source checkout used to stage this script")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = run(args.data, args.primary, args.code_base)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
