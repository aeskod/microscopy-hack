"""Test Wong Fig. 1c channel agreement and low/high spectral shape repeatability."""

from pathlib import Path

import numpy as np

from .experiment import BIAS, NU, file_info
from .fit import affine_fit, wong_on_grid
from .forward import V_CNP, V_PER_NU
from .overlap import _validate


_CALIBRATION_BANDS = ((-32, -24), (24, 32))
_VALIDATION_BANDS = ((-48, -40), (-16, -8), (8, 16), (40, 48))
_SHAPE_BLOCKS = ((-36, -13), (-12, 12), (13, 36))
_SHAPE_GAP_MV = 2
_RATIO_MIN_NA = 0.01
_LOCKIN_RMS_MV = 1.0
_HOLE_NU = NU[NU <= -0.3]


def _current_at(bias, current, at, rms_mv):
    if rms_mv == 0:
        return current[np.searchsorted(bias, at)]

    # First-harmonic lock-in conductance is dI/dV convolved with a semicircle
    # of radius sqrt(2) * V_rms. Use Gauss–Chebyshev quadrature for that weight.
    theta = np.arange(1, 65) * np.pi / 65
    radius = np.sqrt(2) * rms_mv
    if at.min() - radius < bias[0] or at.max() + radius > bias[-1]:
        raise ValueError("Current endpoints need a full lock-in kernel inside the bias grid")
    nodes = at[:, None] + radius * np.cos(theta)
    weights = 2 / 65 * np.sin(theta)**2
    samples = np.asarray([np.interp(nodes, bias, row) for row in current.T])
    return (samples @ weights).T


def _increments(source, rms_mv):
    bias = source["bias"]
    bands = _CALIBRATION_BANDS + _VALIDATION_BANDS
    # The tiny tolerance admits native coordinates serialized just off a boundary.
    starts = np.searchsorted(bias, [lo - 1e-5 for lo, _ in bands])
    ends = np.searchsorted(bias, [hi + 1e-5 for _, hi in bands], side="right") - 1
    if np.any(starts >= ends):
        raise ValueError("Each bias band needs at least two native samples")
    endpoints = bias[np.column_stack((starts, ends))]
    current = _current_at(bias, source["current"], endpoints.ravel(), rms_mv)
    measured = current[1::2] - current[::2]
    # nS * mV = pA. Current has been stored in nA.
    integrated = np.array([
        np.trapezoid(source["didv"][lo:hi + 1], bias[lo:hi + 1], axis=0) / 1000
        for lo, hi in zip(starts, ends)
    ])
    return endpoints, measured, integrated


def _ratio_summary(values):
    quantiles = np.quantile(values, [0.05, 0.5, 0.95]).tolist() if values.size else [None] * 3
    return {"count": int(values.size), "p05_median_p95": quantiles}


def _current_errors(measured, predicted):
    delta = measured - predicted
    rmse = float(np.sqrt(np.mean(delta**2)))
    rms = float(np.sqrt(np.mean(measured**2)))
    return {"rmse_nA": rmse, "mean_residual_nA": float(delta.mean()),
            "rmse_over_rms_current_change": rmse / rms if rms > 0 else None}


def _current_summary(measured, integrated, gain):
    ratio = np.abs(integrated) >= _RATIO_MIN_NA
    return {"points": int(measured.size), "raw": _current_errors(measured, integrated),
            "calibrated": _current_errors(measured, gain * integrated),
            "ratio_measured_over_integrated": _ratio_summary(measured[ratio] / integrated[ratio])}


def _channel_agreement(source, rms_mv):
    endpoints, measured, integrated = _increments(source, rms_mv)
    split = len(_CALIBRATION_BANDS)
    fit, test = slice(None, split), slice(split, None)
    x, y = integrated[fit], measured[fit]
    power = np.sum(x**2)
    if power == 0:
        raise ValueError("Calibration bands have zero integrated conductance")
    gain = max(0., float(np.sum(x * y) / power))

    gates = source["gate"]
    gate_lo, gate_hi = V_CNP + V_PER_NU * _HOLE_NU[[0, -1]]
    hole = (gates >= gate_lo) & (gates <= gate_hi)
    if not hole.any():
        raise ValueError("No raw gate samples inside the shared hole window")
    # A through-zero local slope summarizes all held-out intervals at each gate.
    x_test, y_test = integrated[test], measured[test]
    power_by_gate = np.sum(x_test**2, axis=0)
    use = power_by_gate >= _RATIO_MIN_NA**2
    ratio_by_gate = np.sum(x_test[:, use] * y_test[:, use], axis=0) / power_by_gate[use]
    return {
        "current_smoothing_rms_mV": rms_mv,
        "gain_integrated_to_measured": gain,
        "calibration": _current_summary(y, x, gain),
        "held_out": _current_summary(y_test, x_test, gain),
        "held_out_shared_hole": _current_summary(y_test[:, hole], x_test[:, hole], gain),
        "held_out_local_slopes_by_gate": {
            **_ratio_summary(ratio_by_gate), "gate_V": gates[use].tolist(),
            "ratio": ratio_by_gate.tolist(),
        },
        "bands": [
            {"requested_mV": list(band), "native_mV": endpoints[i].tolist(),
             "split": "calibration" if i < split else "held_out",
             **_current_summary(measured[i], integrated[i], gain)}
            for i, band in enumerate(_CALIBRATION_BANDS + _VALIDATION_BANDS)
        ],
    }


def _center(values):
    return values - values.mean(axis=1, keepdims=True)


def _shape_errors(low, pred):
    """Center within each scored spectrum to measure shape separately from its level."""
    residual = low - pred
    mse = float(np.mean(residual**2))
    centered_mse = float(np.mean(_center(residual)**2))
    total_variance = float(np.var(low))
    within_variance = float(np.mean(_center(low)**2))
    return {"pixels": int(low.size), "rmse_nS": float(np.sqrt(mse)),
            "r2_total": 1 - mse / total_variance if total_variance > 0 else None,
            "centered_rmse_nS": float(np.sqrt(centered_mse)),
            "r2_within_filling": 1 - centered_mse / within_variance if within_variance > 0 else None}


def _per_filling_fit(high, low):
    return np.asarray([affine_fit(x, y) for x, y in zip(high, low)]).T[:, :, None]


def _shape_agreement(low, high):
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        raise ValueError("Wong comparison grid must be fully supported by both panels")
    gain, offset = affine_fit(high.ravel(), low.ravel())
    local_gain, local_offset = _per_filling_fit(high, low)
    centered_gain, _ = affine_fit(_center(high).ravel(), _center(low).ravel())
    centered_pred = centered_gain * _center(high) + low.mean(axis=1, keepdims=True)

    pooled_global, pooled_local = np.empty_like(low), np.empty_like(low)
    folds = []
    for lo, hi in _SHAPE_BLOCKS:
        train = (BIAS < lo - _SHAPE_GAP_MV) | (BIAS > hi + _SHAPE_GAP_MV)
        test = (BIAS >= lo) & (BIAS <= hi)
        a, b = affine_fit(high[:, train].ravel(), low[:, train].ravel())
        a_nu, b_nu = _per_filling_fit(high[:, train], low[:, train])
        pooled_global[:, test] = a * high[:, test] + b
        pooled_local[:, test] = a_nu * high[:, test] + b_nu
        folds.append({"held_out_mV": [lo, hi], "training_bias_points": int(train.sum()),
                      "global_affine": _shape_errors(low[:, test], pooled_global[:, test]),
                      "per_filling_affine": _shape_errors(low[:, test], pooled_local[:, test])})
    return {
        "target": "low", "predictor": "high",
        "nu_range": _HOLE_NU[[0, -1]].tolist(), "bias_mV_range": BIAS[[0, -1]].tolist(),
        "shape_filling_by_bias": list(low.shape),
        "raw": _shape_errors(low, high),
        "global_affine": {"gain": gain, "offset_nS": offset,
                          **_shape_errors(low, gain * high + offset)},
        "centered_common_gain": {"gain": centered_gain, **_shape_errors(low, centered_pred)},
        "per_filling_affine_in_sample": {
            "gain": local_gain[:, 0].tolist(), "offset_nS": local_offset[:, 0].tolist(),
            **_shape_errors(low, local_gain * high + local_offset),
        },
        "held_out_bias_blocks": {
            "gap_mV": _SHAPE_GAP_MV, "folds": folds,
            "global_affine_pooled": _shape_errors(low, pooled_global),
            "per_filling_affine_pooled": _shape_errors(low, pooled_local),
        },
    }


def run_channels(root: Path) -> dict:
    """Return JSON-ready controls for the two raw Wong Device A / AA panels."""
    base = root / "experiment" / "wong2020"
    inputs, channels, sampled = {}, {}, {}
    for panel in ("low", "high"):
        path = base / f"fig1c_{panel}_res.npz"
        inputs[panel] = file_info(path, root)
        with np.load(path, allow_pickle=False) as handle:
            source = {key: np.asarray(handle[key], dtype=float)
                      for key in ("bias", "gate", "didv", "current")}
        _validate(source)
        channels[panel] = {
            "raw_shape_bias_by_gate": list(source["didv"].shape),
            "gate_V_range": source["gate"][[0, -1]].tolist(),
            "lockin_matched": _channel_agreement(source, _LOCKIN_RMS_MV),
            "unfiltered_current": _channel_agreement(source, 0.),
        }
        sampled[panel] = wong_on_grid(source, _HOLE_NU, BIAS)["didv"]
    return {"inputs": inputs, "ratio_min_integrated_nA": _RATIO_MIN_NA,
            "channels": channels, "shape_repeatability": _shape_agreement(**sampled)}
