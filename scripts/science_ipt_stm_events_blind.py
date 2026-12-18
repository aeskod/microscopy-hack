"""Compare reproducibility of local spectral changes in measured Wong and Oh AA maps."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import os

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from cascade_hunters.io import data_dir, gate_to_nu, load_experiment


PANELS = {
    "low": ("wong2020", "fig1c_low_res", 6.0, 1.0),
    "high": ("wong2020", "fig1c_high_res", 6.0, 1.0),
    "oh": ("oh2021", "fig1c", 0.25, 0.5),
}
SEED = 84271
ENERGY = np.arange(-32.0, 32.1, 0.5)
DW = 0.5
DN = 0.02
TOLERANCES = (0.1, 0.2)
HOLES = (-3.6, -0.4)
ELECTRONS = (0.4, 3.6)


@dataclass(frozen=True)
class Event:
    nu: float
    score: float
    profile: np.ndarray | None = None


def instrument_sigma(temperature, lockin_rms):
    return np.hypot(np.pi / np.sqrt(3) * 0.08617333262 * temperature, lockin_rms / np.sqrt(2))


def shape(bias, nu, didv, temperature, lockin_rms, resolution):
    extra = np.sqrt(resolution**2 - instrument_sigma(temperature, lockin_rms)**2)
    fine_bias = np.arange(np.ceil(bias[0] / DW), np.floor(bias[-1] / DW) + 1) * DW
    spectra = interp1d(bias, didv, axis=0)(fine_bias)
    spectra = gaussian_filter1d(spectra, extra / DW, axis=0)
    spectra = spectra[(fine_bias >= ENERGY[0]) & (fine_bias <= ENERGY[-1])]
    profile = np.maximum(spectra - np.quantile(spectra, 0.05, axis=0), 0)
    area = np.trapezoid(profile, ENERGY, axis=0)
    if not np.all(np.isfinite(area) & (area > 0)):
        raise ValueError("Invalid conductance profiles")
    fine_nu = np.arange(np.ceil(nu[0] / DN), np.floor(nu[-1] / DN) + 1) * DN
    return fine_nu, interp1d(nu, profile / area, axis=1)(fine_nu)


def on_side(nu, limits):
    return limits[0] - 1e-9 <= nu <= limits[1] + 1e-9


def isolated(events):
    kept = []
    for event in sorted(events, key=lambda event: -event.score):
        if all(abs(event.nu - old.nu) >= 0.44 - 1e-9 for old in kept):
            kept.append(event)
    return sorted(kept, key=lambda event: event.nu)


def signed_widths(profile):
    widths = []
    for sign in (-1, 1):
        signed = sign * profile
        mask = signed > signed.max() * 0.25
        edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
        widths.append(float(np.diff(edges.reshape(-1, 2), axis=1).max() * DW) if edges.size else 0.0)
    return widths


def local_changes(nu, profile, broad):
    narrow = gaussian_filter1d(profile, 0.12 / DN, axis=1, order=1) / DN
    trend = gaussian_filter1d(profile, broad / DN, axis=1, order=1) / DN
    residual = narrow - trend
    change = 0.5 * np.trapezoid(abs(residual), ENERGY, axis=0)
    trend_size = 0.5 * np.trapezoid(abs(trend), ENERGY, axis=0)
    indices, _ = find_peaks(change, height=0.12, prominence=0.08)
    events = [Event(float(nu[i]), float(change[i]), residual[:, i]) for i in indices]
    return events, change, trend_size


def coherent(events):
    return [event for event in events if min(signed_widths(event.profile)) >= 3.0]


def peak_changes(nu, profile):
    coarse_nu = np.arange(np.ceil((nu[0] - 1e-9) / 0.1), np.floor((nu[-1] + 1e-9) / 0.1) + 1) * 0.1
    midpoint = (coarse_nu[1:] + coarse_nu[:-1]) / 2
    spectra = interp1d(nu, profile, axis=1)(np.clip(coarse_nu, nu[0], nu[-1]))
    ridge = ENERGY[spectra.argmax(axis=0)]
    jumps = abs(np.diff(ridge))
    return [Event(float(midpoint[i]), float(jumps[i])) for i in np.flatnonzero(jumps >= 8.0)]


def match(left, right, tolerance):
    """Ordered, maximum-cardinality matching with minimum total distance."""
    table = [[(0., ()) for _ in range(len(right) + 1)] for _ in range(len(left) + 1)]
    for i, a in enumerate(left, start=1):
        for j, b in enumerate(right, start=1):
            options = [table[i - 1][j], table[i][j - 1]]
            gap = abs(a.nu - b.nu)
            if gap <= tolerance + 1e-9:
                distance, pairs = table[i - 1][j - 1]
                options.append((distance + gap, (*pairs, (i - 1, j - 1))))
            table[i][j] = min(options, key=lambda item: (-len(item[1]), item[0]))
    return [(left[i], right[j]) for i, j in table[-1][-1][1]]


def cosine(a, b):
    if a.profile is None:
        return None
    return float(np.dot(a.profile, b.profile) / (np.linalg.norm(a.profile) * np.linalg.norm(b.profile)))


def describe(event):
    out = {"nu": event.nu, "score": event.score}
    if event.profile is not None:
        out["max_gain_meV"] = float(ENERGY[event.profile.argmax()])
        out["max_loss_meV"] = float(ENERGY[event.profile.argmin()])
    return out


def pair_rows(pairs):
    return [{"a": a.nu, "b": b.nu, "cosine": cosine(a, b)} for a, b in pairs]


def shifted_control(left, right, limits, tolerance, count):
    start, stop = limits
    length = stop - start
    shifts = np.arange(0.20 + DN, length - 0.20 - 1e-9, DN)
    counts = []
    for shift in shifts:
        moved = sorted((Event(start + (b.nu - start + shift) % length, b.score) for b in right),
                       key=lambda event: event.nu)
        counts.append(len(match(left, moved, tolerance)))
    return {"n_shifts": len(counts), "equal_or_more": int(np.count_nonzero(np.asarray(counts) >= count)),
            "mean_matches": float(np.mean(counts))}


def recalibrate(event, left_shift, right_shift, calibration):
    lo, hi = calibration["V_g_nu_minus4"], calibration["V_g_nu_plus4"]
    voltage = (lo + hi) / 2 + (hi - lo) / 8 * event.nu
    corrected = 8 * (voltage - lo - left_shift) / (hi + right_shift - lo - left_shift) - 4
    return Event(corrected, event.score, event.profile)


def compare(panels, method, calibrations):
    output = {}
    low, high, oh = (panels[name]["holes"][method] for name in PANELS)
    for tolerance in TOLERANCES:
        repeated = match(low, high, tolerance)
        anchors = [Event((a.nu + b.nu) / 2, (a.score + b.score) / 2,
                         None if a.profile is None else (a.profile + b.profile) / 2) for a, b in repeated]
        transferred = match(anchors, oh, tolerance)
        calibration_counts = [
            len(match([recalibrate(k, dl, dr, calibrations["low"]) for k in anchors],
                      [recalibrate(k, shift, shift, calibrations["oh"]) for k in oh], tolerance))
            for dl in (-0.5, 0.5) for dr in (-0.5, 0.5) for shift in (0.0, 0.15)
        ]
        symmetry = {}
        for panel in ("low", "oh"):
            holes = panels[panel]["holes"][method]
            electrons = panels[panel]["electrons"][method]
            reflected = [Event(-k.nu, k.score, None if k.profile is None else -k.profile[::-1])
                         for k in reversed(holes)]
            symmetry[panel] = pair_rows(match(reflected, electrons, tolerance))
        output[tolerance] = {
            "wong": pair_rows(repeated),
            "wong_control": shifted_control(low, high, HOLES, tolerance, len(repeated)),
            "oh": pair_rows(transferred),
            "oh_control": shifted_control(anchors, oh, HOLES, tolerance, len(transferred)),
            "oh_calibration_match_range": [min(calibration_counts), max(calibration_counts)],
            "symmetry": symmetry,
        }
    return output


def panel_events(nu, profile, broad):
    candidates, changes, trend = local_changes(nu, profile, broad)
    local = coherent(candidates)
    ridge = peak_changes(nu, profile)
    smooth = gaussian_filter1d(profile, 0.40 / DN, axis=1)
    smooth_candidates, _, _ = local_changes(nu, smooth, broad)
    results = {}
    for side, limits in (("holes", HOLES), ("electrons", ELECTRONS)):
        if nu[0] > limits[0] or nu[-1] < limits[1]:
            results[side] = {"shape": [], "peak": [], "covered": False}
            continue
        selected = (nu >= limits[0]) & (nu <= limits[1])
        results[side] = {
            "shape": isolated(k for k in local if on_side(k.nu, limits)),
            "peak": isolated(k for k in ridge if on_side(k.nu, limits)),
            "smooth_shape": [describe(k) for k in isolated(k for k in coherent(smooth_candidates)
                                                            if on_side(k.nu, limits))],
            "pre_width_candidates": [{**describe(k), "signed_widths_meV": signed_widths(k.profile)}
                                     for k in candidates if on_side(k.nu, limits)],
            "change_integral": float(np.trapezoid(changes[selected], nu[selected])),
            "trend_integral": float(np.trapezoid(trend[selected], nu[selected])),
            "covered": True,
        }
    return results


def synthetic_control(bias, nu, temperature, lockin, resolution, broad):
    rng = np.random.default_rng(SEED)
    w, g = bias[:, None], nu[None, :]

    def peak(center, width):
        return np.exp(-0.5 * ((w - center) / width)**2) / width

    background = 0.02 + peak(-11.0 + 0.8 * g, 4.0 + 0.15 * g) + 0.7 * peak(13.0 + 0.7 * g, 5.0)
    noise = rng.normal(0.0, 0.001, size=background.shape)
    blur = instrument_sigma(temperature, lockin) / np.median(np.diff(bias))
    nominal = (-3.23, -2.58, -1.67, -0.73, 0.82, 1.68, 2.67, 3.31)
    output = []
    for strength in (0.0, 0.14, 0.30):
        # Alternating step redistributes weight between inner and outer peaks.
        gate_steps = sum((-1)**i * np.tanh((g - loc) / 0.07) / 2 for i, loc in enumerate(nominal))
        signal = background + strength * gate_steps * (peak(-4.0, 3.0) - peak(14.0, 5.0))
        signal = gaussian_filter1d(signal, blur, axis=0) + noise
        fine_nu, spectrum = shape(bias, nu, signal, temperature, lockin, resolution)
        candidates, _, _ = local_changes(fine_nu, spectrum, broad)
        local = coherent(candidates)
        side_results = {}
        for side, limits in (("holes", HOLES), ("electrons", ELECTRONS)):
            if fine_nu[0] > limits[0] or fine_nu[-1] < limits[1]:
                continue
            found = isolated(k for k in local if on_side(k.nu, limits))
            planted = [Event(x, strength) for x in nominal if strength and on_side(x, limits)]
            recovered = match(planted, found, 0.10)
            side_results[side] = {"found": [k.nu for k in found], "recovered": pair_rows(recovered),
                                  "planted": len(planted)}
        output.append({"strength": strength, "sides": side_results})
    return output


def run():
    raw = {}
    geometry = {}
    calibrations = {}
    for panel, (dataset, name, temperature, lockin) in PANELS.items():
        blob = load_experiment(dataset, name)
        bias = blob["bias"]
        nu = gate_to_nu(blob["gate"], blob["panel_meta"])
        raw[panel] = bias, nu, blob["didv"], temperature, lockin
        calibrations[panel] = blob["panel_meta"]["gate_to_filling"]
        geometry[panel] = {
            "gate_step_volts": float(np.median(np.diff(blob["gate"]))),
            "nu_step": float(np.median(np.diff(nu))),
            "bias_step_meV": float(np.median(np.diff(bias))),
            "input_sha256": sha256((data_dir() / "experiment" / dataset / f"{name}.npz").read_bytes()).hexdigest(),
            "meta_sha256": sha256((data_dir() / "experiment" / dataset / "meta.json").read_bytes()).hexdigest(),
        }
    results = {}
    for resolution, broad in ((1.5, 0.40), (2.0, 0.40), (1.5, 0.33), (1.5, 0.48)):
        events, controls = {}, {}
        for panel, (bias, nu, signal, temperature, lockin) in raw.items():
            grid, profile = shape(bias, nu, signal, temperature, lockin, resolution)
            events[panel] = panel_events(grid, profile, broad)
            controls[panel] = synthetic_control(bias, nu, temperature, lockin, resolution, broad)
        comparisons = {method: compare(events, method, calibrations) for method in ("shape", "peak")}
        low_electrons = events["low"]["electrons"]["shape"]
        oh_electrons = events["oh"]["electrons"]["shape"]
        electron_diagnostic = {tol: pair_rows(match(low_electrons, oh_electrons, tol)) for tol in TOLERANCES}
        for panel in events.values():
            for side in panel.values():
                for method in ("shape", "peak"):
                    side[method] = [describe(k) for k in side[method]]
        results[f"{resolution}_{broad}"] = {"events": events, "comparisons": comparisons, "synthetic": controls,
                                           "exploratory_electron_comparison": electron_diagnostic}
    return {"revision": os.environ.get("STUDY_REVISION"), "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "panels": geometry, "seed": SEED, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "events.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
