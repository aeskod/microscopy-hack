"""Necessary representability conditions on a measured pair of spectral measures.

For the SU(N) density interaction, -Tr(Sigma_dyn G) is a positive bilinear
form in their spectral weights. Any omitted positive mass only increases it.
"""
import numpy as np
from scipy.special import expit

from .ipt_reference import pair_min


def fermi_secant(x, y, beta):
    """Positive kernel -(f(x)-f(y))/(x-y), including the coincident limit."""
    x, y = np.broadcast_arrays(x, y)
    if beta <= 0:
        raise ValueError("Positive inverse temperature required")
    delta = x - y
    close = abs(beta * delta) < 1e-7
    k = np.divide(expit(-beta*y) - expit(-beta*x), delta,
                  out=np.zeros_like(delta, dtype=float), where=~close)
    if close.any():
        t = beta * (x[close] + y[close]) / 2
        k[close] = beta * expit(t) * expit(-t)
    return k


def bin_kernel(w, beta, half_width):
    """Minimum secant on each pair of bins, by separate unimodality."""
    w = np.asarray(w, float)
    if (w.ndim != 1 or not np.all(np.diff(w) > 0) or half_width < 0 or
            not np.isfinite(w).all() or not np.isfinite([beta, half_width]).all()):
        raise ValueError("Invalid bin geometry")
    if half_width == 0:
        return fermi_secant(w[:, None], w[None, :], beta)
    result = np.full((len(w), len(w)), np.inf)
    for s in (-half_width, half_width):
        for t in (-half_width, half_width):
            for i in range(0, len(w), 128):
                sl = slice(i, i+128)
                np.minimum(result[sl], fermi_secant(w[sl, None] + s, w[None, :] + t, beta),
                           out=result[sl])
    return result


def pair_headroom(n, error=0., flavors=8):
    """Upper bound on n^2-Dmin(n) for any n in the specified error interval."""
    n = np.asarray(n)
    if np.any((n < 0) | (n > 1)) or np.any(np.asarray(error) < 0):
        raise ValueError("Invalid density or uncertainty")
    left, right = np.maximum(0, n - error), np.minimum(1, n + error)
    # Between adjacent integer charges this function is convex.
    points = [left, right] + [np.clip(i/flavors, left, right) for i in range(1, flavors)]
    return np.maximum.reduce([x*x - pair_min(x, flavors) for x in points])


def collision_integral(a, s, kernel):
    """Rows of already integrated spectral masses of G and Sigma, in that order."""
    if (a.shape != s.shape or a.ndim != 2 or kernel.shape != (a.shape[1], a.shape[1])
            or np.any(a < 0) or np.any(s < 0) or not np.isfinite(a).all()
            or not np.isfinite(s).all()):
        raise ValueError("Nonnegative paired measures on the same grid required")
    return np.einsum("ij,ij->i", a @ kernel, s)


def removed(weights, cost, fraction):
    """Largest loss of a linear form on deleting up to a fraction of total mass."""
    if weights.shape != cost.shape or not 0 <= fraction <= 1:
        raise ValueError("Invalid deletion budget or coefficients")
    order = np.argsort(-cost, axis=1)
    mass = np.take_along_axis(weights, order, axis=1)
    budget = fraction * weights.sum(axis=1, keepdims=True)
    used = np.clip(budget - (np.cumsum(mass, axis=1) - mass), 0., mass)
    return np.sum(used * np.take_along_axis(cost, order, axis=1), axis=1)


def integral_limits(edges, a, s, kernel, beta, u, losses=(.001, .005, .01)):
    """Conservative bounds for *interval* masses, no supplied filling required.

    Extra nonnegative mass, including outside the window, is unrestricted.
    A must normalize to one. Within each interval measures may move freely.
    """
    ma = a.sum(axis=1)
    ms = s.sum(axis=1)
    lo = a @ expit(-beta * edges[1:])
    holes = a @ expit(beta * edges[:-1])
    ka, ks = a @ kernel, s @ kernel.T
    lower = np.einsum("ij,ij->i", ka, s)
    for frac in losses:
        lower_i = lower - removed(a, ks, frac) - removed(s, ka, frac)
        # In removing both sets of masses their intersection is subtracted
        # twice. This weakens the lower bound in the safe direction.
        l = np.maximum(lo - frac*ma, 0.)
        h = np.minimum(1 - holes + frac*ma, 1.)
        incompatible = (1-frac)*ma > 1 + 1e-10
        l, h = np.where(incompatible, 0., l), np.where(incompatible, 1., h)
        best = np.clip(.5, l, h)
        d = pair_headroom((l+h)/2, (h-l)/2) - lower_i/(7*u)
        moment_slack = 7*u*u*best*(1-best) - 6*u*lower_i - (1-frac)*ms
        yield frac, incompatible, l, h, lower_i, d, moment_slack
