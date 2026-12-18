"""Causal SU(N) modified IPT. Independent of the two real-axis codes.

All energies in meV, beta in inverse meV. The self-energy excludes Hartree.
The interpolation is evaluated through normalized spectral measures.
"""
from math import comb

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp, zeta


def pair_min(n, flavors=8):
    """Sharp lower bound for two distinct flavors at a fixed mean charge."""
    m = flavors * np.asarray(n)
    k = np.floor(m)
    return k * (2 * m - k - 1) / (flavors * (flavors - 1))


def moment(n, pair, u, flavors=8):
    """Coefficient of 1/z in the dynamical self-energy."""
    return u**2 * (flavors - 1) * (n + (flavors - 2) * pair - (flavors - 1) * n**2)


def atom(beta, u, mu, flavors=8):
    """Exact log transition weights without a subtraction near shell saturation."""
    m = np.arange(flavors + 1)
    charge = m - flavors / 2
    lp = np.log([comb(flavors, i) for i in range(flavors + 1)])
    lp -= beta * charge * (u * charge / 2 - mu)
    lp -= logsumexp(lp)
    energies = u * (charge[:-1] + .5) - mu
    lw = np.logaddexp(lp[:-1] + np.log(flavors - m[:-1]),
                      lp[1:] + np.log(m[1:])) - np.log(flavors)
    return energies, lw


def atomic_inverse(z, beta, u, mu, flavors=8):
    """Atomic variance divided by dynamical self-energy via pairwise differences.

    For probabilities p_i and poles e_i, G = sum p_i/(z-e_i) and
    G Sigma_dyn = sum_{i<j} p_i p_j (e_i-e_j)^2 / [(z-e_i)(z-e_j)].
    Divide by the variance in log space before evaluating the normalized sum.
    """
    if u <= 0 or beta <= 0 or flavors < 2:
        raise ValueError("Positive U, beta and at least two flavors required")
    e, lw = atom(beta, u, mu, flavors)
    i, j = np.triu_indices(flavors, 1)
    lv = lw[i] + lw[j] + 2 * np.log(u * (j - i))
    v = np.exp(lv - logsumexp(lv))
    g = 1 / (np.asarray(z)[..., None] - e)
    # For the relevant temperatures the number of populated sectors is small.
    keep = v > 1e-20
    return (g @ np.exp(lw)) / ((g[..., i[keep]] * g[..., j[keep]]) @ v[keep])


def interpolate(z, s2, beta, u, mu, mt, n, pair, n0, flavors=8):
    """IPT from an independent second-order kernel and specified atomic reference."""
    if u == 0:
        return np.zeros_like(z, dtype=complex)
    q = u**2 * (flavors - 1) * n0 * (1 - n0)
    m = moment(n, pair, u, flavors)
    if q <= 0 or m < 0:
        raise ValueError("Zero auxiliary variance or negative self-energy moment")
    inv = atomic_inverse(z, beta, u, mu, flavors)
    return m / (q / s2 - (z + mt) + inv)


def discrete_second(z, beta, u, poles, weights, flavors=8):
    """Direct Lehmann triple sum. For small discrete bath references only."""
    poles, weights = np.asarray(poles), np.asarray(weights)
    if (poles.ndim != 1 or weights.shape != poles.shape or len(poles) > 32 or
            np.any(weights < 0) or not np.isclose(weights.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError("Use at most 32 poles with normalized nonnegative weights")
    p, h = weights * expit(-beta * poles), weights * expit(beta * poles)
    e = (poles[:, None, None] + poles[None, :, None] - poles[None, None, :]).ravel()
    w = (p[:, None, None] * p[None, :, None] * h[None, None, :] +
         h[:, None, None] * h[None, :, None] * p[None, None, :]).ravel()
    return u**2 * (flavors - 1) * ((1 / (np.asarray(z)[..., None] - e)) @ w)


def two_level(z, beta, u, bath, hybrid, n, flavors=8):
    """Exact auxiliary two-level system at the required occupation."""
    def levels(mt):
        e, vec = np.linalg.eigh([[-mt, hybrid], [hybrid, bath]])
        return e, vec[0]**2

    def residual(mt):
        e, p = levels(mt)
        return p @ expit(-beta * e) - n

    limit = 100 * (1 / beta + abs(hybrid) + abs(bath) + 1)
    mt = brentq(residual, -limit, limit, xtol=1e-13)
    return mt, discrete_second(z, beta, u, *levels(mt), flavors)


class Matsubara:
    """Positive fermionic frequencies and antiperiodic imaginary-time transforms."""

    def __init__(self, beta, size):
        if beta <= 0 or size < 32 or int(size) != size:
            raise ValueError("Positive beta and at least 32 positive frequencies required")
        self.beta, self.size = beta, int(size)
        self.z = 1j * (np.arange(size) + .5) * (2 * np.pi / beta)
        # Occupations and Sigma G sums both start at order 1/omega^2 in Re.
        # Fit powers 2..6 to the last half. Odd powers allow constant damping.
        k = np.arange(size) + .5
        powers = np.arange(2, 7)
        x = k[-(size // 2):] / size
        missing = zeta(powers, size + .5) * float(size)**powers
        self.weights = np.ones(size)
        self.weights[-len(x):] += missing @ np.linalg.pinv(x[:, None]**(-powers))
        self.weights *= 2 / beta
        self.phase = np.exp(-1j * np.pi * np.arange(2 * size) / (2 * size))
        self.t = np.linspace(0, beta, 2 * size + 1)

    def trace(self, g):
        """Fermionic sum of a function with zero 1/z moment (otherwise add half its moment)."""
        return float(self.weights @ g.real)

    def occ(self, g):
        return .5 + self.trace(g)

    def tau(self, g, first, second):
        """Inverse transform, subtracting analytic tails through 1/z^3."""
        t = self.t
        r = g - (1 + (first + second / self.z) / self.z) / self.z
        vals = (np.fft.fft(r, 2 * self.size) * self.phase).real * (2 / self.beta)
        return np.r_[vals, -vals[0]] - .5 + first * (t / 2 - self.beta / 4) + second * t * (self.beta - t) / 4

    def transform(self, y):
        """Fourier integral of the piecewise cubic interpolant, including endpoints.

        Third derivatives jump only at spline knots. Integration by parts four
        times gives three boundary moments and the transform of a step function.
        """
        from scipy.interpolate import CubicSpline
        spline = CubicSpline(self.t, y)
        z = self.z
        a0 = -y[0] - y[-1]
        a1 = spline(0., 1) + spline(self.beta, 1)
        a2 = -spline(0., 2) - spline(self.beta, 2)
        step = 6 * spline.c[0]
        integral = (2 * self.size * np.fft.ifft(step * self.phase.conj())[:self.size]
                    * np.expm1(z * self.t[1]) / z)
        return (a0 + (a1 + (a2 - integral) / z) / z) / z

    def sigma2(self, g0, mt, bath_variance, u, flavors=8):
        gt = self.tau(g0, -mt, mt**2 + bath_variance)
        return (flavors - 1) * u**2 * self.transform(gt * gt * gt[::-1])
