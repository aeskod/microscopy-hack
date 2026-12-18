"""Simultaneous regional RMSE with a single nonnegative gain and free offset."""

from dataclasses import dataclass
from math import ceil

import numpy as np

NU = np.arange(-33, 34) / 10
BIAS = np.arange(-36., 37.)
NOISE = (0.25, 0.5, 1.0)
DELTAS = (0., 1.25, 2.5, 5., 7.5, 10.)
FINE = tuple(f"{side}_{band}" for side in ("H", "N", "E") for band in ("minus", "zero", "plus"))
COARSE = ("H", "N", "E")


def regions():
    """Fixed filling stripes crossed with negative, central and positive bias."""
    return tuple(rows[:, None] & cols for rows in (NU < -1, abs(NU) <= 1, NU > 1)
                 for cols in (BIAS < -10, abs(BIAS) <= 10, BIAS > 10))


def threshold(scores, alpha=0.05):
    """Upper order statistic of the true-model profiled maxima, calibration only."""
    values = np.asarray(scores)
    if (values.ndim != 1 or not np.isfinite(values).all() or (values < 0).any()
            or not 0 < alpha < 1):
        raise ValueError("Expected finite nonnegative errors and 0 < alpha < 1")
    k = ceil((len(values) + 1) * (1 - alpha))
    if k > len(values):
        raise ValueError("Insufficient calibration trials")
    return float(np.partition(values, k - 1)[k - 1])


@dataclass
class Moments:
    """Regional sufficient statistics, region first, then template and target."""
    mx: np.ndarray
    my: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    cov: np.ndarray

    def select(self, i, j):
        return Moments(self.mx[:, i], self.my[:, j], self.vx[:, i],
                       self.vy[:, j], self.cov[:, i, j])


def moments(x, y, masks):
    """Inputs are stacks of maps. Accumulate all products in double precision."""
    def parts(a, mask):
        p = np.ascontiguousarray(a[:, mask], dtype=float)
        mean = p.mean(1)
        p -= mean[:, None]
        return mean, np.einsum("ij,ij->i", p, p) / p.shape[1], p

    rows = []
    for mask in masks:
        mx, vx, dx = parts(x, mask)
        my, vy, dy = parts(y, mask)
        rows.append((mx, my, vx, vy, dx @ dy.T / dx.shape[1]))
    return Moments(*(np.stack(col) for col in zip(*rows)))


def merge(m, weights):
    """Combine consecutive triplets of bias bands, retaining between-band terms."""
    w = np.asarray(weights).reshape(-1, 3)
    w = w / w.sum(1, keepdims=True)

    def avg(a):
        return np.einsum("ij,ij...->i...", w, a.reshape(*w.shape, *a.shape[1:]))

    mx, my = avg(m.mx), avg(m.my)
    cov = avg(m.cov + m.mx[:, :, None] * m.my[:, None, :]) - mx[:, :, None] * my[:, None, :]
    return Moments(mx, my, avg(m.vx + m.mx**2) - mx**2, avg(m.vy + m.my**2) - my**2, cov)


def _offset(centers, variances, slopes, mx):
    """Minimize max_r v_r + (b - c_r)^2. Return b and a gain subgradient / 2.

    Start at the largest variance. Keep a left and right parabola whose
    intersection gives a lower bound on the envelope minimum. A violated
    parabola replaces the support on its own side, increasing the bound.
    """
    n = centers.shape[1]
    k = np.arange(n)
    lo = variances.argmax(0)
    hi = lo.copy()
    b = centers[lo, k]
    for _ in range(centers.shape[0] ** 2 + 1):
        loss = variances + (b - centers)**2
        j = loss.argmax(0)
        update = loss[j, k] > loss[lo, k] + 1e-11
        if not update.any():
            break
        left = centers[j, k] < b
        lo = np.where(update & left, j, lo)
        hi = np.where(update & ~left, j, hi)
        l, h = centers[lo, k], centers[hi, k]
        diff = np.divide(variances[hi, k] - variances[lo, k], h - l,
                         out=np.zeros(n), where=h > l)
        b = np.clip((l + h + diff) / 2, l, h)
        # A single dominant parabola can replace both supports.
        lo = np.where(b >= h, hi, lo)
        hi = np.where(b <= l, lo, hi)
    else:
        raise ArithmeticError("Offset envelope did not converge")
    l, h = centers[lo, k], centers[hi, k]
    right = np.divide(b - l, h - l, out=np.zeros(n), where=h > l)
    grad = slopes + (b - centers) * mx
    return b, (1 - right) * grad[lo, k] + right * grad[hi, k]


def minimax(m, iterations=24):
    """Convex minimax affine fit, batched over columns of paired moments.

    Each within-region variance is a quadratic in gain. Beyond every
    regional intercept-only RMSE bound at gain zero there is no improvement.
    """
    low = np.zeros(m.mx.shape[1])
    zero_bound = (m.vy + m.my**2).max(0)
    high = np.sqrt((zero_bound + m.vy.max(0)) / m.vx.max(0)) * 2
    for _ in range(iterations):
        gain = (low + high) / 2
        slopes = gain * m.vx - m.cov
        var = m.vy + gain * (slopes - m.cov)
        offset, deriv = _offset(m.my - gain * m.mx, var, slopes, m.mx)
        low = np.where(deriv < 0, gain, low)
        high = np.where(deriv < 0, high, gain)
    errors = var + (gain * m.mx + offset - m.my)**2
    return np.maximum(errors, 0), gain, offset


def bounds(m):
    """Regional lower bounds (separate affine fits) and one shared feasible fit."""
    bound = np.zeros(m.cov.shape[1:])
    # Least squares under equal regional weights, including group means.
    mx, my = m.mx.mean(0), m.my.mean(0)
    vx = m.vx.mean(0) + m.mx.var(0)
    gain = np.maximum(0, (m.cov.mean(0) + m.mx.T @ m.my / len(m.mx)
                          - mx[:, None] * my) / vx[:, None])
    upper = np.zeros_like(bound)
    for x, y, xx, yy, xy in zip(m.mx, m.my, m.vx, m.vy, m.cov):
        local = np.maximum(xy, 0)**2 / np.maximum(xx[:, None], 1e-30)
        np.maximum(bound, yy - local, out=bound)
        error = yy + gain * (gain * xx[:, None] - 2 * xy)
        error += (gain * (x - mx)[:, None] - (y - my))**2
        np.maximum(upper, error, out=upper)
    return bound, upper


def search(m, n_models, best, iterations=24):
    """Min over designs of max regional RMSE, never the reverse.

    Rows are design-major. Prune only if a lower bound is already worse
    than a known feasible score for this same model and target.
    """
    lower, upper = bounds(m)
    shape = (-1, n_models, best.shape[1])
    limit = np.minimum(best**2, upper.reshape(shape).min(0))
    keep = lower.reshape(shape) <= limit + 1e-10
    i, j = np.nonzero(keep.reshape(lower.shape))
    for start in range(0, len(i), 16384):
        a, b = i[start:start + 16384], j[start:start + 16384]
        errors, _, _ = minimax(m.select(a, b), iterations)
        np.minimum.at(best, (a % n_models, b), np.sqrt(errors.max(0)))
    return len(i)
