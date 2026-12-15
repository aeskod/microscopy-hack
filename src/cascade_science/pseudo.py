"""Seeded sensitivity experiments on the official, closed 86-point library.

The distortion levels are analyst-chosen stress tests. They represent no
measured distribution of errors for the Wong instrument or sample.
"""

from collections import Counter
from dataclasses import asdict

import numpy as np
from scipy.ndimage import gaussian_filter

from .forward import Nuisance, render


_MILD_AXES = {
    "cnp_shift_v": (-0.5, 0.5),
    "gate_scale": (0.97, 1.03),
    "bias_offset_mv": (-1.25, 1.25),
    "bias_scale": (0.97, 1.03),
    "tip_nu_per_mv": (-0.0035, 0.0035),
    "sigma_e_mv": (0.4, 2.3),
    "sigma_nu": (0.02, 0.09),
    "r_cf": (0.06, 0.16),
}
_STRONG_AXES = {
    "cnp_shift_v": (-1.0, 1.0),
    "gate_scale": (0.94, 1.06),
    "bias_offset_mv": (-2.5, 2.5),
    "bias_scale": (0.94, 1.06),
    "tip_nu_per_mv": (-0.006, 0.006),
    "sigma_e_mv": (1.5, 4.0),
    "sigma_nu": (0.06, 0.14),
    "r_cf": (0.04, 0.23),
}
_MILD_RESPONSE = {
    "log_gain": (-0.2, 0.2),
    "log_bias_tilt": (-0.16, 0.16),
    "log_gate_tilt": (-0.20, 0.20),
    "log_gate_curvature": (-0.14, 0.14),
    "column_jitter_sd": (0.01, 0.04),
    "white_noise_rms": (0.015, 0.035),
    "correlated_noise_rms": (0.015, 0.035),
    "background_tilt_rms": (-0.06, 0.06),
    "background_offset_rms": (-0.04, 0.04),
}
_STRONG_RESPONSE = {
    "log_gain": (-0.5, 0.5),
    "log_bias_tilt": (-0.35, 0.35),
    "log_gate_tilt": (-0.45, 0.45),
    "log_gate_curvature": (-0.25, 0.25),
    "column_jitter_sd": (0.04, 0.12),
    "white_noise_rms": (0.04, 0.09),
    "correlated_noise_rms": (0.04, 0.10),
    "background_tilt_rms": (-0.15, 0.15),
    "background_offset_rms": (-0.10, 0.10),
}


def _draw(ranges, rng):
    return {name: rng.uniform(low, high) for name, (low, high) in ranges.items()}


def _instrument_response(signal, fill, energy, response, glitch_log_gain, rng):
    """Vary the tunnelling gain by energy and by gate column, then add noise."""
    f = fill / np.max(np.abs(fill))
    e = energy / np.max(np.abs(energy))
    column_gain = (
        response["log_gate_tilt"] * f
        + response["log_gate_curvature"] * f**2
        + rng.normal(0, response["column_jitter_sd"], len(fill))
        + glitch_log_gain
    )
    gain = np.exp(response["log_gain"] + column_gain[:, None] + response["log_bias_tilt"] * e)
    signal_rms = float(np.sqrt(np.mean(np.square(signal, dtype=float))))
    correl = gaussian_filter(rng.standard_normal(signal.shape), sigma=(1.2, 1.6), mode="reflect")
    correl -= correl.mean()
    correl /= max(correl.std(), np.finfo(float).tiny)
    additive = (
        response["background_offset_rms"]
        + response["background_tilt_rms"] * e
        + response["white_noise_rms"] * rng.standard_normal(signal.shape)
        + response["correlated_noise_rms"] * correl
    )
    return signal * gain + signal_rms * additive


def make_pseudo_trials(theory, nu, bias, reference, seed):
    """Return trial maps as (trial, filling, bias) and their generator metadata.

    For each library point generate one unperturbed reference and two trials at
    each distortion level. Both distorted levels include response variation not
    modeled by a single affine intensity correction. Smooth variation by gate
    mimics the effect of a changing tip height without fitting a setpoint model.
    The strong level adds infrequent column gains and includes coordinate errors
    outside the nominal bounds of the real-data analysis.
    """
    nu = np.asarray(nu)
    bias = np.asarray(bias)
    expected = (len(theory.points), len(nu), len(bias))
    if reference.shape != expected:
        raise ValueError(f"expected reference shape {expected}, got {reference.shape}")
    rng = np.random.default_rng(seed)
    arrays = np.empty((5 * expected[0], *expected[1:]), dtype=reference.dtype)
    rows = []
    for index, point in enumerate(theory.points):
        arrays[index] = reference[index]
        rows.append({
            "level": "clean",
            "replicate": 0,
            "truth_index": index,
            "truth_name": point.name,
            **asdict(Nuisance()),
            **dict.fromkeys(_MILD_RESPONSE, 0.0),
            "glitch_columns": "",
            "glitch_log_gains": "",
        })

    levels = (
        ("mild", _MILD_AXES, _MILD_RESPONSE, 0.0),
        ("strong", _STRONG_AXES, _STRONG_RESPONSE, 0.04),
    )
    for level, axis_ranges, response_ranges, glitch_probability in levels:
        for replicate in range(2):
            for index, point in enumerate(theory.points):
                nuisance = Nuisance(**_draw(axis_ranges, rng))
                response = _draw(response_ranges, rng)
                glitch_columns = np.flatnonzero(rng.random(len(nu)) < glitch_probability)
                glitch_log_gain = np.zeros(len(nu))
                glitch_log_gain[glitch_columns] = rng.normal(0.0, 0.45, len(glitch_columns))
                signal = render(theory, nu, bias, nuisance, model=index)[0]
                arrays[len(rows)] = _instrument_response(signal, nu, bias, response, glitch_log_gain, rng)
                rows.append({
                    "level": level,
                    "replicate": replicate,
                    "truth_index": index,
                    "truth_name": point.name,
                    **asdict(nuisance),
                    **response,
                    "glitch_columns": ";".join(str(column) for column in glitch_columns),
                    "glitch_log_gains": ";".join(str(glitch_log_gain[column]) for column in glitch_columns),
                })
    return arrays, rows


def _rates(rows):
    keys = ("exact", "near", "theta_exact", "eps_exact", "w0w1_exact")
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def summarize_trials(scores, rows, points, candidate_indices=None):
    """Score a closed library; a subset restricts both truths and candidates.

    Ranks are one-based. Exactly equal scores use the official index order.
    Scores within 1e-7 of the minimum are also counted separately so near ties
    remain visible when the ranking distinguishes them at full precision.
    """
    scores = np.asarray(scores)
    if scores.shape != (len(points), len(rows)):
        raise ValueError("scores must have shape (library points, trials)")
    candidates = np.arange(len(points)) if candidate_indices is None else np.asarray(candidate_indices)
    if (candidates.ndim != 1 or not len(candidates) or candidates.dtype.kind not in "iu"
            or np.any(candidates < 0) or np.any(candidates >= len(points))
            or len(np.unique(candidates)) != len(candidates)):
        raise ValueError("candidate_indices must contain unique valid library indices")
    allowed = set(candidates.tolist())
    candidates = np.sort(candidates)
    if not np.isfinite(scores[candidates]).all():
        raise ValueError("eligible candidate scores must be finite")

    trials = []
    for index, row in enumerate(rows):
        truth_idx = row["truth_index"]
        if truth_idx not in allowed:
            continue
        ordered = candidates[np.argsort(scores[candidates, index], kind="stable")]
        winner_idx = int(ordered[0])
        truth, winner = points[truth_idx], points[winner_idx]
        theta_error = abs(winner.theta - truth.theta)
        eps_error = abs(winner.eps - truth.eps)
        ratio_error = abs(winner.w0w1 - truth.w0w1)
        score_gap = scores[truth_idx, index] - scores[winner_idx, index]
        rank = int(np.flatnonzero(ordered == truth_idx)[0]) + 1
        trials.append({
            **row,
            "prediction_index": winner_idx,
            "prediction_name": winner.name,
            "truth_theta": truth.theta,
            "truth_eps": truth.eps,
            "truth_w0w1": truth.w0w1,
            "prediction_theta": winner.theta,
            "prediction_eps": winner.eps,
            "prediction_w0w1": winner.w0w1,
            "truth_rank": rank,
            "truth_score": float(scores[truth_idx, index]),
            "best_score": float(scores[winner_idx, index]),
            "truth_score_gap": float(score_gap),
            "n_best_tied_at_1e_7": int(np.sum(scores[candidates, index] <= scores[winner_idx, index] + 1e-7)),
            "exact": winner_idx == truth_idx,
            "near": theta_error <= 0.02 + 1e-9 and eps_error <= 1 + 1e-9 and ratio_error < 1e-9,
            "theta_exact": theta_error < 1e-9,
            "eps_exact": eps_error < 1e-9,
            "w0w1_exact": ratio_error < 1e-9,
            "abs_theta_error": theta_error,
            "abs_eps_error": eps_error,
            "abs_w0w1_error": ratio_error,
        })

    summaries = {}
    for level in dict.fromkeys(row["level"] for row in trials):
        selected = [row for row in trials if row["level"] == level]
        truth_ids = sorted({row["truth_index"] for row in selected})
        rep_ids = sorted({row["replicate"] for row in selected})
        common_errs = Counter(
            (row["truth_name"], row["prediction_name"]) for row in selected if not row["exact"]
        )
        ranks = [row["truth_rank"] for row in selected]
        summaries[level] = {
            "n_trials": len(selected),
            "n_truths": len(truth_ids),
            **_rates(selected),
            "replicates": {
                str(rep): _rates([row for row in selected if row["replicate"] == rep]) for rep in rep_ids
            },
            "truth_rank_median": float(np.median(ranks)),
            "truth_rank_p90": float(np.quantile(ranks, 0.90)),
            "truth_top3": float(np.mean(np.asarray(ranks) <= 3)),
            "numerically_tied_best_n": sum(row["n_best_tied_at_1e_7"] > 1 for row in selected),
            "absolute_errors": {
                param: {
                    "mean": float(np.mean([row[f"abs_{param}_error"] for row in selected])),
                    "p90": float(np.quantile([row[f"abs_{param}_error"] for row in selected], 0.90)),
                }
                for param in ("theta", "eps", "w0w1")
            },
            "top_confusions": [
                {"truth": pair[0], "chosen": pair[1], "n": count}
                for pair, count in common_errs.most_common(10)
            ],
        }
    return summaries, trials
