"""Fixed-current setpoint normalization for simulated Wong conductance maps."""

from dataclasses import astuple

import numpy as np

from .forward import render


_SETPOINTS_MV = {"set100": -100, "set75": -75}
_BIAS_MV = np.arange(min(_SETPOINTS_MV.values()), 37, dtype=float)
_ZERO = np.searchsorted(_BIAS_MV, 0)
_MAP = slice(np.searchsorted(_BIAS_MV, -36), None)


def templates(theory, nu, nuisance):
    """Render raw and setpoint-normalized maps as (model, filling, bias).

    Use a padded theory grid (±140 meV for the reference nuisance bounds).
    The normalized variants have unit mean conductance between the chosen
    setpoint and zero, leaving the absolute current scale to the fit.
    """
    nu = np.asarray(nu)
    if nu.ndim != 1 or not nu.size or not np.isfinite(nu).all():
        raise ValueError("Expected a nonempty one-dimensional grid of finite fillings")
    if (not np.isfinite(astuple(nuisance)).all()
            or min(nuisance.gate_scale, nuisance.bias_scale) <= 0
            or min(nuisance.sigma_e_mv, nuisance.sigma_nu) < 0):
        raise ValueError("Expected finite nuisance values with positive scales and nonnegative widths")

    wide = render(theory, nu, _BIAS_MV, nuisance)
    if not np.isfinite(wide).all():
        raise ValueError("Rendered conductance must be finite")
    raw = wide[..., _MAP]
    result = {"raw": raw}
    for name, bias in _SETPOINTS_MV.items():
        start = np.searchsorted(_BIAS_MV, bias)
        interval = wide[..., start:_ZERO + 1].astype(np.float64)
        mean = np.trapezoid(interval, axis=-1) / -bias
        if np.any(mean <= 0):
            raise ValueError(f"Mean conductance must be positive at the {bias} mV setpoint")
        result[name] = raw / mean[..., None]
    return result
