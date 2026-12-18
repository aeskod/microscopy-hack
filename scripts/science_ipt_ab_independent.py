"""Independent remote-band onsets and blocked cross-prediction for Wong Fig. 3."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks
from scipy.special import ndtr


MODELS = {
    "primary": (10.2, 1.0, 2),
    "short": (7.8, 1.0, 2),
    "long": (12.0, 1.0, 2),
    "sharp": (10.2, 0.6, 2),
    "broad": (10.2, 1.8, 2),
    "linear": (10.2, 1.0, 1),
}
SEED = 62144
RESOLUTION = 2.2


def onset(bias, spectra, sign, model=MODELS["primary"], limits=(25, 88)):
    """Fit one outward rising smooth hinge and polynomial background at each trial bias."""
    energy, score = onset_profile(bias, spectra, sign, model, limits)
    best = np.argmax(score, axis=0)
    position, peak = onset_peak(energy, score, best)
    boundary = (best <= 1) | (best >= len(energy) - 2)
    secondary = np.full(spectra.shape[1], -np.inf)
    for j, column in enumerate(score.T):
        peaks, _ = find_peaks(column)
        peaks = peaks[np.abs(energy[peaks] - energy[best[j]]) >= 4.8]
        if peaks.size:
            secondary[j] = column[peaks].max()
    flags = (peak < 5).astype(int) + 2 * boundary + 4 * (secondary >= 0.85 * peak)
    return position, peak, flags


def onset_profile(bias, spectra, sign, model, limits=(25, 88)):
    halfwidth, width, degree = model
    outward = sign * bias[::sign]
    y = spectra[::sign]
    step = np.median(np.diff(outward))
    if not np.allclose(np.diff(outward), step, atol=5e-4):
        raise ValueError("Onset fit requires a regular increasing bias grid")
    noise = np.median(np.abs(np.diff(y[outward > 15], n=2, axis=0)), axis=0)
    noise = np.maximum(noise / (0.67449 * np.sqrt(6)), 1e-10)
    # Winsorize isolated pixel departures before projecting onto the onset template.
    center = median_filter(y, size=(3, 1), mode="nearest")
    y = center + np.clip(y - center, -5 * noise, 5 * noise)
    radius = round(halfwidth / step)
    samples = np.arange(-radius, radius + 1)
    candidates = np.flatnonzero((outward >= limits[0]) & (outward <= limits[1]))
    candidates = candidates[(candidates >= radius) & (candidates < len(outward) - radius)]
    if len(candidates) < 3:
        raise ValueError("Insufficient bias coverage for the onset search")
    x = samples * step
    background = np.polynomial.legendre.legvander(x / halfwidth, degree)
    hinge = width * np.logaddexp(0, x / width)
    template = hinge - background @ np.linalg.lstsq(background, hinge, rcond=None)[0]
    template /= np.linalg.norm(template)
    # For z > 0, z² gives the reduction of squared error in noise units.
    score = np.einsum("w,cwg->cg", template, y[candidates[:, None] + samples]) / noise
    return sign * outward[candidates], score


def onset_peak(energy, score, best):
    columns = np.arange(score.shape[1])
    peak = score[best, columns]
    boundary = (best == 0) | (best == len(energy) - 1)
    left = score[np.maximum(best - 1, 0), columns]
    right = score[np.minimum(best + 1, len(energy) - 1), columns]
    denom = np.maximum(2 * peak - left - right, 1e-12)
    step = np.median(np.diff(energy))
    shift = np.where(boundary, 0, 0.5 * np.clip((right - left) / denom, -1, 1) * step)
    return energy[best] + shift, peak


def continuous_branch(gate, energy, score, penalty):
    contrast = np.arcsinh(np.maximum(score, 0) / 3)
    step = np.median(abs(np.diff(energy)))
    cost = penalty * ((energy[:, None] - energy[None, :]) / step) ** 2
    direction = np.zeros(score.shape, dtype=int)
    objective = contrast[:, 0]
    candidates = np.arange(len(energy))
    for j, gap in enumerate(np.diff(gate), start=1):
        proposal = objective[:, None] - cost * 0.5 / gap
        best = proposal.argmax(axis=0)
        objective = proposal[best, candidates] + contrast[:, j]
        direction[:, j] = best
    path = np.empty(len(gate), dtype=int)
    path[-1] = np.argmax(objective)
    for j in range(len(gate) - 1, 0, -1):
        path[j - 1] = direction[path[j], j]
    return onset_peak(energy, score, path)


def affine(gate, values, query):
    slope, intercept = np.polyfit(gate, values, deg=1)
    return intercept + slope * query


def rmse(values, axis=None):
    return np.sqrt(np.mean(np.square(values), axis=axis))


def blocked_transfer(gate, edges, count, extract=None):
    """Leave each interior contiguous block out of the correction and both baselines."""
    block = np.full(len(gate), -1, dtype=int)
    errors = np.full((len(gate), 2, 4), np.nan)
    for idx, start in enumerate(range(1, len(gate) - 1, count)):
        stop = min(start + count, len(gate) - 1)
        test = np.arange(start, stop)
        train = (np.arange(len(gate)) < start) | (np.arange(len(gate)) >= stop)
        block[test] = idx
        fitted, heldout = (edges[train], edges[test]) if extract is None else extract(train, test)
        for target in [0, 1]:
            source = 1 - target
            delta = fitted[:, target] - fitted[:, source]
            transfer = heldout[:, source] + affine(gate[train], delta, gate[test])
            constant = heldout[:, source] + np.mean(delta)
            linear = affine(gate[train], fitted[:, target], gate[test])
            interpolation = np.interp(gate[test], gate[train], fitted[:, target])
            errors[test, target] = (
                np.stack([transfer, constant, linear, interpolation], axis=1) - heldout[:, target, None]
            )
    return block, errors


def transfer_report(block, errors, seed):
    valid = block >= 0
    ids = np.unique(block[valid])
    if not len(ids):
        return None
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(ids), size=(2000, len(ids)))
    sums = np.stack([np.square(errors[block == i]).sum(axis=0) for i in ids])
    sizes = np.array([(block == i).sum() for i in ids])
    draws = np.sqrt(sums[samples].sum(axis=1) / sizes[samples].sum(axis=1)[:, None, None])
    point = rmse(errors[valid], axis=0)
    gain = draws[:, :, 0, None] - draws[:, :, 2:]
    return {
        "n": int(valid.sum()), "blocks": len(ids), "rmse": point.tolist(),
        "rmse_95pct_block_bootstrap": np.quantile(draws, [0.025, 0.975], axis=0).tolist(),
        "transfer_minus_baselines_95pct": np.quantile(gain, [0.025, 0.975], axis=0).tolist(),
        "per_block_rmse": np.sqrt(sums / sizes[:, None, None]).tolist(),
    }


def features(gate, energies, scale=2.0):
    """Find signed curvature excursions without using integer fillings as inputs."""
    step = np.median(np.diff(gate))
    smooth = gaussian_filter1d(energies, 0.75 / step)
    offset = round(scale / step)
    contrast = smooth[offset:-offset] - (smooth[:-2 * offset] + smooth[2 * offset:]) / 2
    points, _ = find_peaks(abs(contrast), height=RESOLUTION, distance=round(2 / step))
    return np.column_stack([gate[points + offset], contrast[points]])


def tracked_report(bias, gate, spectra, scope, output, name):
    profiles = [onset_profile(bias, spectra, sign, MODELS["primary"]) for sign in [1, -1]]
    cropped = [(energy, score[:, scope]) for energy, score in profiles]
    gates = gate[scope]
    report = {}
    tracks = []
    for penalty in [0.12, 0.24, 0.48]:
        edges = np.column_stack([continuous_branch(gate, energy, score, penalty)[0] for energy, score in profiles])
        tracks.append(edges)
        diff = edges[scope, 0] - edges[scope, 1]
        summary = {"edge_delta_slope": np.polyfit(gates, diff, 1)[0],
                   "edge_delta_affine_rmse": rmse(diff - affine(gates, diff, gates)),
                   "features": [features(gates, row).tolist() for row in edges[scope].T],
                   "transfer": {}}

        def measure_heldout(train, test):
            fitted, heldout = [], []
            for energy, score in cropped:
                path, _ = continuous_branch(gates[train], energy, score[:, train], penalty)
                center = np.interp(gates[test], gates[train], path)
                inside = abs(energy[:, None] - center) <= 8
                best = np.argmax(np.where(inside, score[:, test], -np.inf), axis=0)
                fitted.append(path)
                heldout.append(onset_peak(energy, score[:, test], best)[0])
            return np.column_stack(fitted), np.column_stack(heldout)

        for length in [11, 21]:
            block, errors = blocked_transfer(gates, edges[scope], length, extract=measure_heldout)
            summary["transfer"][str(length)] = transfer_report(block, errors, SEED)
            if length == 11:
                for label, side in [("negative_gate", gates < -1.1), ("positive_gate", gates >= -1.1)]:
                    summary[label] = transfer_report(np.where(side, block, -1), errors, SEED)
        report[str(penalty)] = summary
    columns = "gate_V," + ",".join(f"{s}_{p}_edge_meV" for p in report for s in ["plus", "minus"])
    np.savetxt(output / f"{name}_tracked.csv", np.column_stack([gate, *tracks]),
               header=columns, delimiter=",", comments="")
    return report


def synthetic(seed=SEED, mode="common"):
    rng = np.random.default_rng(seed)
    gate = np.arange(-45, 45.1, 0.5)
    bias = np.arange(-100, 100, 0.6)
    modulation = 5 * np.sin(gate * 0.57) + 2 * np.cos(gate * 0.17)
    edges = np.column_stack([59 - 0.25 * gate, -57 - 0.34 * gate]) - modulation[:, None]
    if mode == "different":
        edges[:, 1] += 7 * np.cos(gate * 0.57)
    x = bias[:, None] / 100
    y = (1.7 + 1.2 * x + 4 * x**2) * (1 + 0.12 * np.cos(gate * 0.42))
    for index, sign in enumerate([1, -1]):
        distance = sign * (bias[:, None] - edges[:, index])
        width = 1.0 + 0.35 * np.cos(gate * 0.7 + index)
        z = distance / width
        gaussian_hinge = distance * ndtr(z) + width * np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)
        strength = 0.36 * (1 + 0.45 * np.cos(gate * 0.26 + index))
        if mode == "fading" and sign < 0:
            strength = strength * (1 - 0.98 * np.exp(-((gate - 15) / 7) ** 2))
            y += 0.31 * np.maximum(distance - 13, 0) * np.exp(-((gate - 15) / 7) ** 2)
        y += strength * gaussian_hinge
    y += rng.normal(0, 0.11, y.shape)
    for i, j in zip(rng.integers(0, len(bias), 50), rng.integers(0, len(gate), 50)):
        y[i, j] += rng.choice([-1, 1]) * 5
    return bias, gate, y, edges


def analyze(bias, gate, spectra, scope, output, name, truth=None):
    full = np.stack([[onset(bias, spectra, sign, model) for sign in [1, -1]] for model in MODELS.values()])
    edges = full[:, :, 0].transpose(0, 2, 1)
    diff = edges[:, :, 0] - edges[:, :, 1]
    residuals = np.array([
        np.column_stack([row[:, i] - affine(gate[scope], row[scope, i], gate) for i in [0, 1]])
        for row in edges
    ])
    report = {"gate_range_V": [gate[scope][0], gate[scope][-1]], "models": {}}
    for idx, model in enumerate(MODELS):
        row = edges[idx]
        report["models"][model] = {
            "flag_counts": {str(bit): ((full[idx, :, 2, :][:, scope].astype(int) & bit) > 0).sum(axis=1).tolist()
                            for bit in [1, 2, 4]},
            "edge_delta_median": float(np.median(diff[idx, scope])),
            "edge_delta_slope": np.polyfit(gate[scope], diff[idx, scope], deg=1)[0],
            "edge_delta_affine_rmse": rmse(residuals[idx, scope, 0] - residuals[idx, scope, 1]),
            "edge_affine_rmse": rmse(residuals[idx, scope], axis=0).tolist(),
            "edge_affine_correlation": np.corrcoef(residuals[idx, scope].T)[0, 1],
            "common_peak_to_peak": np.ptp(residuals[idx, scope].mean(axis=1)),
            "model_minus_primary_affine_rmse": rmse(residuals[idx, scope] - residuals[0, scope], axis=0).tolist(),
            "features": [features(gate[scope], row[scope, i]).tolist() for i in [0, 1]],
            "transfer": {},
        }
        model_report = report["models"][model]
        for length in [11, 21]:
            block, errors = blocked_transfer(gate[scope], row[scope], length)
            model_report["transfer"][str(length)] = transfer_report(block, errors, SEED)
            if idx == 0 and length == 11:
                clean = np.all(full[0, :, 2, :][:, scope] == 0, axis=0)
                model_report["clean_transfer"] = transfer_report(np.where(clean, block, -1), errors, SEED)
                for label, side in [("negative_gate", gate[scope] < -1.1), ("positive_gate", gate[scope] >= -1.1)]:
                    model_report[label] = transfer_report(np.where(side, block, -1), errors, SEED)
        if truth is not None:
            error = row[scope] - truth[scope]
            model_report["truth_rmse"] = rmse(error, axis=0).tolist()
            model_report["truth_median_abs_error"] = np.median(abs(error), axis=0).tolist()
            model_report["truth_95pct_abs_error"] = np.quantile(abs(error), 0.95, axis=0).tolist()
    with (output / f"{name}_edges.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["gate_V", "bias0_didv_nS", "in_scope"] + [
            f"{model}_{side}_{key}" for model in MODELS for side in ["plus", "minus"]
            for key in ["edge_meV", "contrast_z", "flags", "negative_affine_residual_meV"]
        ] + ["primary_common_meV"])
        for j, value in enumerate(gate):
            writer.writerow([value, spectra[np.argmin(abs(bias)), j], int(scope[j])] + [
                number for idx in range(len(MODELS)) for k in [0, 1]
                for number in [edges[idx, j, k], full[idx, k, 1, j], int(full[idx, k, 2, j]), -residuals[idx, j, k]]
            ] + [-residuals[0, j].mean()])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="existing per-run output directory")
    parser.add_argument("--fig3b", action="store_true", help="include the different-field/setpoint control")
    args = parser.parse_args()
    data = Path(os.environ["CASCADE_HUNTERS_DATA"]) / "experiment/wong2020"
    meta = data / "meta.json"
    metadata = json.loads(meta.read_text())
    summary = {"seed": SEED, "models": MODELS, "files_sha256": {}, "panels": {}, "synthetic": {},
               "targets": ["plus", "minus"], "predictors": ["transfer", "constant", "affine", "interpolation"]}
    files = [meta, Path(__file__).resolve()]
    for panel in ["fig3a", "fig3b"] if args.fig3b else ["fig3a"]:
        source = data / metadata["panels"][panel]["file"]
        files.append(source)
        with np.load(source) as arrays:
            bias, gate, spectra = (arrays[key] for key in ["bias", "gate", "didv"])
        cal = metadata["panels"][panel]["gate_to_filling"]
        scope = (gate >= cal["V_g_nu_minus4"]) & (gate <= cal["V_g_nu_plus4"])
        summary["panels"][panel] = analyze(bias, gate, spectra, scope, args.output, panel)
        summary["panels"][panel]["tracked"] = tracked_report(bias, gate, spectra, scope, args.output, panel)
    for mode in ["common", "different", "fading"]:
        bias, gate, spectra, edges = synthetic(mode=mode)
        summary["synthetic"][mode] = analyze(bias, gate, spectra, abs(gate) <= 39, args.output, mode, edges)
        summary["synthetic"][mode]["tracked"] = tracked_report(
            bias, gate, spectra, abs(gate) <= 39, args.output, mode
        )
    summary["files_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    with (args.output / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
