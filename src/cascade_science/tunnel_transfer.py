"""Remove a static energy response and a gate-dependent positive gain in STM maps."""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from .periodic_spectra import basis, predictor


def gaussian_rows(x, center, sigma):
    """Integrate the piecewise-linear interpolant, conditional on being within x.

    The second result is the discarded Gaussian probability, not a tail estimate
    for the conductance. There is no continuation of the map beyond its ends.
    """
    x, center = np.asarray(x, float), np.asarray(center, float)
    if (x.ndim != 1 or len(x) < 2 or not np.all(np.diff(x) > 0) or
            not np.isfinite(center).all() or not np.isfinite(sigma) or sigma < 0):
        raise ValueError("Invalid interpolation grid or smoothing width")
    if sigma == 0:
        if center.min() < x[0] or center.max() > x[-1]:
            raise ValueError("Interpolation outside measured support")
        op = np.stack([np.interp(center, x, y) for y in np.eye(len(x))], axis=-1)
        return op, np.zeros_like(center)
    z = (x-center[..., None])/sigma
    p = np.diff(ndtr(z), axis=-1)
    # Integral of (u - left) / dx against the normal density over [left, right].
    density = np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    fraction = (-sigma*np.diff(density, axis=-1)+(center[..., None]-x[:-1])*p)/np.diff(x)
    weights = np.zeros_like(z)
    weights[..., 1:] = fraction
    weights[..., :-1] += p-fraction
    area = p.sum(axis=-1)
    if np.min(area) < 1.e-3 or weights.min() < -1.e-10:
        raise ArithmeticError("Ill-conditioned truncated Gaussian")
    weights = np.maximum(weights, 0.)
    return weights/weights.sum(axis=-1, keepdims=True), 1.-area


@dataclass(frozen=True)
class Band:
    keep: np.ndarray
    root: np.ndarray

    @classmethod
    def interval(cls, energy, lo, hi):
        """Trapezoids over each connected component. No integral across a masked gap."""
        energy = np.asarray(energy, float)
        keep = (abs(energy) >= lo) & (abs(energy) <= hi)
        if energy.ndim != 1 or not np.all(np.diff(energy) > 0) or not 0 <= lo < hi:
            raise ValueError("Invalid band")
        mass = (np.diff(energy)/2)*(keep[1:] & keep[:-1])
        w = (np.r_[0., mass]+np.r_[mass, 0.])[keep]
        if len(w) < 2 or min(w) <= 0:
            raise ValueError("Band is undersampled")
        return cls(keep, np.sqrt(w/w.sum()))

    def transform(self, signal):
        y = signal[..., self.keep]
        if not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError("Log contrasts require positive, finite measured pixels")
        z = np.log(y)
        return (z-(z@(self.root**2))[..., None])*self.root

    def arithmetic(self, z):
        y = z/self.root
        y = np.exp(y-np.max(y, axis=-1, keepdims=True))
        return self.root*y/(y@(self.root**2))[..., None]


def profile(q, y, x, train, order):
    """Positive exponent multiplying the model log-contrasts, after removal of a trend."""
    p = predictor(basis(q, order=order), train)
    trend = p@y[train]
    residual = x-p@x[:, train]
    a, b = residual[:, train], y[train]-trend[train]
    xx = np.einsum("ijk,ijk->i", a, a)
    xy = np.einsum("ijk,jk->i", a, b)
    yy = np.sum(b**2)
    gain = np.zeros_like(xy)
    np.divide(np.maximum(xy, 0.), xx, out=gain, where=xx > 1.e-20)
    return trend, residual, gain, yy+xx-2*xy, yy-gain*xy
