"""Joint calibration of two sides of a conductance map on a finite library."""

from dataclasses import asdict

import numpy as np

from . import pseudo
from .forward import Nuisance, render


def side_masks(nu, bias, keep=None):
    window = ((np.abs(nu[:, None]) >= 0.3) & (np.abs(nu[:, None]) <= 3.3)
              & (np.abs(bias) <= 36))
    if keep is not None:
        window &= keep
    return window & (nu[:, None] > 0), window & (nu[:, None] < 0)


def _standardize(maps, mask, *, target=False):
    rows = np.ascontiguousarray(maps[:, mask], dtype=np.float64)
    if rows.shape[1] < 2 or not np.isfinite(rows).all():
        raise ValueError("Each side needs at least two finite observations")
    constant = np.ptp(rows, axis=1) == 0
    if target and constant.any():
        raise ValueError("Constant targets have undefined normalized error")
    rows -= rows.mean(axis=1, keepdims=True)
    rows[constant] = 0
    norms = np.sqrt(np.einsum("ij,ij->i", rows, rows))
    np.divide(rows, norms[:, None], out=rows, where=norms[:, None] > 0)
    return rows


def _loss(templates, targets):
    """Analytic SSE/SST with nonnegative gain and free offset, per side."""
    corr = templates @ targets.T
    np.clip(corr, 0, 1, out=corr)
    return 1 - corr**2


class JointSearch:
    """Stream calibrations in order. Each has the same physical candidates.

    At fixed calibration the unrestricted product minimum separates exactly.
    The diagonal (same index on both sides) is always included in that product.
    """

    def __init__(self, maps, masks):
        self.masks = masks
        self.targets = [_standardize(maps, mask, target=True) for mask in masks]
        self.count = 0
        self.best = {}
        for key in ("common", "split"):
            self.best[key] = {
                "error": np.full(len(maps), np.inf),
                **{field: np.zeros(len(maps), dtype=int)
                   for field in ("profile", "electron", "hole")},
            }

    def update(self, templates, batch=512):
        """Accept (profiles, models, filling, bias), chunk comparisons by map."""
        profiles, models, nf, nv = templates.shape
        flat = templates.reshape(-1, nf, nv)
        x_e, x_h = [_standardize(flat, mask) for mask in self.masks]
        y_e, y_h = self.targets
        for start in range(0, len(y_e), batch):
            sl = slice(start, start + batch)
            e = _loss(x_e, y_e[sl]).reshape(profiles, models, -1)
            h = _loss(x_h, y_h[sl]).reshape(profiles, models, -1)
            for k in range(profiles):
                both = (e[k] + h[k]) / 2
                same = both.argmin(axis=0)
                cols = np.arange(len(same))
                self._record("common", sl, k, both[same, cols], same, same)
                i, j = e[k].argmin(axis=0), h[k].argmin(axis=0)
                self._record("split", sl, k, (e[k, i, cols] + h[k, j, cols]) / 2, i, j)
        self.count += profiles

    def _record(self, key, sl, k, error, electron, hole):
        best = self.best[key]
        better = error < best["error"][sl]
        best["error"][sl][better] = error[better]
        best["profile"][sl][better] = self.count + k
        best["electron"][sl][better] = electron[better]
        best["hole"][sl][better] = hole[better]

    def snapshot(self):
        if not self.count:
            raise ValueError("No profiles evaluated")
        out = {f"{key}_{name}": values.copy()
               for key, best in self.best.items() for name, values in best.items()}
        out["delta"] = out["common_error"] - out["split_error"]
        if not np.isfinite(out["delta"]).all() or np.any(out["delta"] < 0):
            raise ArithmeticError("Invalid nested comparison")
        return out


# Ordered pairs allow both assignments to the two sides, including at grid edges.
CONTRASTS = {"theta": ("theta", 0.02), "eps": ("eps", 2),
             "ratio": ("w0w1", 0.1), "wide": ("w0w1", 0.2)}


def pairs(points, contrast):
    field, step = CONTRASTS[contrast]
    for i, a in enumerate(points):
        for j, b in enumerate(points):
            if all(abs(abs(getattr(a, key) - getattr(b, key))
                       - (step if key == field else 0)) < 1e-9
                   for key in ("theta", "eps", "w0w1")):
                yield i, j


def design(points, repeats):
    """Use separate draws for calibration, false alarms and each contrast."""
    diagonal = [(i, i) for i in range(len(points))]
    for i, j in diagonal:
        yield "clean", "reference", 0, i, j
    for level in ("mild", "strong"):
        for group, n in repeats.items():
            choices = diagonal if group in ("calibrate", "validate") else list(pairs(points, group))
            for rep in range(n):
                for i, j in choices:
                    yield level, group, rep, i, j


def simulate(theory, nu, bias, level, electron, hole, rng):
    """Render a full map with one calibration and one joint noise realization."""
    if level == "mild":
        axes, response, prob = pseudo._MILD_AXES, pseudo._MILD_RESPONSE, 0.0
    elif level == "strong":
        axes, response, prob = pseudo._STRONG_AXES, pseudo._STRONG_RESPONSE, 0.04
    else:
        raise ValueError(level)
    setting = Nuisance(**pseudo._draw(axes, rng))
    params = pseudo._draw(response, rng)
    glitches = np.flatnonzero(rng.random(len(nu)) < prob)
    log_gain = np.zeros(len(nu))
    log_gain[glitches] = rng.normal(0, 0.45, len(glitches))
    signal = render(theory, nu, bias, setting, model=electron)[0]
    if hole != electron:
        signal[nu < 0] = render(theory, nu[nu < 0], bias, setting, model=hole)[0]
    measured = pseudo._instrument_response(signal, nu, bias, params, log_gain, rng)
    return measured, {**asdict(setting), **params,
                      "glitches": " ".join(f"{k}={log_gain[k]}" for k in glitches)}


def controls(scores, rows):
    """95% order statistic learned only on calibration controls, strict alarm."""
    result = {}
    for level in ("mild", "strong"):
        groups = {}
        for i, row in enumerate(rows):
            if row["level"] == level:
                groups.setdefault(row["group"], []).append(i)
        delta = scores["delta"]
        null = delta[groups["calibrate"]]
        threshold = float(np.sort(null)[int(np.ceil(0.95 * len(null))) - 1])
        result[level] = {
            "threshold": threshold,
            "at_least_wong": int(np.count_nonzero(null >= delta[0])),
            "max_common": float(scores["common_error"][groups["calibrate"]].max()),
            "max_split": float(scores["split_error"][groups["calibrate"]].max()),
            "groups": {
                group: {"n": len(idx), "alarms": int(np.count_nonzero(delta[idx] > threshold)),
                        "median_delta": float(np.median(delta[idx])),
                        "median_common": float(np.median(scores["common_error"][idx])),
                        "median_split": float(np.median(scores["split_error"][idx]))}
                for group, idx in groups.items()},
        }
    return result
