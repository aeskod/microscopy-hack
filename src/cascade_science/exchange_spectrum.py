"""Exchange scale of the symmetric SU(N) Anderson impurity with a single bath level.

Set U=1, t=v/U, r=t², xi=beta*v²/U. The limiting bath spectrum and all
coefficients are calculated from multiplets alone, without diagonalizing the
interacting impurity. The finite-t approximation is local to this limit.
"""
from dataclasses import dataclass
from math import comb, fsum

import numpy as np
from scipy.optimize import brentq

from .satellite import check
from .two_site import exchange_multiplets


@dataclass(frozen=True)
class ExchangeSpectrum:
    n: int
    xi: float
    k: float
    c: np.ndarray  # |E|/(U*r)
    rho: np.ndarray  # bath weights, both signs combined
    d: np.ndarray  # limiting low self-energy poles, same scale
    b: np.ndarray  # combined pole masses divided by U²*r

    @property
    def w(self):
        return self.rho*self.c**2

    @property
    def h(self):
        return 4*(self.n-2)*self.k/(9*self.n)

    def inner(self, omega):
        z = np.asarray(omega, complex)[..., None]
        return (z/(z**2-self.c**2)) @ self.w


def _complement(c, rho):
    """Partial fractions of -1/omega - 1/L(omega), removing the linear part."""
    weight = rho*c**2
    total = weight.sum()
    u = np.sqrt(weight/total)
    u[0] += 1
    q = np.eye(len(c))-2*np.outer(u, u)/(u @ u)
    h = (q*c**2) @ q.T
    squares, eig = np.linalg.eigh(h[1:, 1:])
    couplings = eig.T @ h[1:, 0]
    return np.sqrt(squares), couplings**2/(total*squares)


def coefficients(n, xi):
    """Exact exchange spectrum from adding a tagged bath electron.

    xi=0 means the right limit in the scaling theory. At very large xi
    exponentially small probabilities can underflow to zero and are dropped.
    """
    if not np.isfinite(xi) or xi < 0:
        raise ValueError("Require nonnegative finite xi")
    levels = exchange_multiplets(n)
    peak = max(levels)

    def boltzmann(k):
        return np.exp(float(xi)*(k-peak))

    z = fsum(g*boltzmann(k) for k, g in levels.items())
    mean = fsum(k*g*boltzmann(k) for k, g in levels.items())/z
    lines = {}
    for k in range(n):
        for d in range(n-k):
            s2 = n-2*d-k
            choices = comb(n-1, k)*comb(n-1-k, d)
            for l in range(k//2+1):
                j2 = k-2*l
                if abs(s2) > j2:
                    continue
                g = choices*(comb(k, l)-(comb(k, l-1) if l else 0))
                a = j2*(j2+2)-s2**2
                for delta, numerator in ((2*(j2+s2+1), j2-s2+2), (-2*(j2-s2+1), j2+s2)):
                    if not numerator:
                        continue
                    # The other occupation of f is included by particle-hole symmetry.
                    p = numerator/(2*(j2+1))
                    value = 2*g*p*(boltzmann(a)+boltzmann(a+delta))/z
                    if value > 0:
                        lines.setdefault(abs(delta), []).append(value)
    c = np.array(sorted(lines), dtype=float)
    rho = np.array([fsum(lines[x]) for x in c])
    if not np.isclose(rho.sum(), 1., rtol=1.e-12, atol=0.):
        raise ArithmeticError("Incomplete bath trace")
    d, b = _complement(c, rho)
    return ExchangeSpectrum(n, xi, mean, c, rho, d, b)


@dataclass(frozen=True)
class ThermalSpectrum:
    t: float
    limit: ExchangeSpectrum
    e: np.ndarray
    w: np.ndarray
    poles: np.ndarray
    residues: np.ndarray
    x: float  # X = <(M-m)²/2>
    y: float  # Y = <dK/dv>
    mass: float  # C/U²

    def green(self, z):
        z = np.asarray(z, complex)[..., None]
        return (z/(z**2-self.e**2)) @ self.w

    def sigma(self, z):
        z = np.asarray(z, complex)[..., None]
        return (z/(z**2-self.poles**2)) @ self.residues

    def balance(self):
        r, n = self.t**2, self.limit.n
        th = np.tanh(self.e*(self.limit.xi/(2*r)))
        return dict(norm=self.w.sum()-1, second=self.w @ self.e**2-r-self.mass,
                    hybrid=self.y+n*self.t*(self.w @ (th/self.e)),
                    equal=self.x-(n/8-n*(self.w @ (self.e*th))/4-self.t*self.y/4),
                    centered=self.w @ ((self.e-.5)**2+self.e*(1-th))-r-self.t*self.y/n-2*self.x,
                    closure=self.mass-.25-2*(n-2)*self.x/n)


def predict(n, xi, t, method="resolved"):
    """Positive construction. 'compressed' collapses the inner lines to one pair.

    'cold' uses the T=0 coefficients with finite-temperature occupations.
    None of these approximations is intended for a bath with other levels.
    """
    check(n, t)
    if xi <= 0 or not np.isfinite(xi) or method not in ("resolved", "compressed", "cold"):
        raise ValueError("Positive finite xi and a known method required")
    s = coefficients(n, xi)
    r = t*t
    if not 0 < r < 1:
        raise ValueError("Require representable 0 < t² < 1")
    a = np.sqrt(1+s.k) if method != "cold" else n+1
    high = 225*s.h/64 if method != "cold" else 25*(n*n-4)/16
    poles = np.array([a*t, 2.])
    extra = np.array([high*r])
    if method == "resolved":
        poles = np.r_[poles, s.d*r]
        extra = np.r_[extra, s.b*r]
    keep = extra > 0
    poles, extra = poles[np.r_[True, keep]], extra[keep]
    if extra.sum() >= .25:
        raise ValueError("Small-t positivity bound exceeded")

    def spectrum(mass):
        residues = np.r_[mass-extra.sum(), extra]
        matrix = np.diag(np.r_[0., poles])
        matrix[0] = np.r_[t, np.sqrt(residues)]
        left, e, vt = np.linalg.svd(matrix)
        q = (left*np.tanh(e*(xi/(2*r)))) @ vt
        y = -n*q[0, 0]
        x = n/8-n/4*(matrix[0, 1:] @ q[0, 1:])
        idx = np.argsort(e)
        return ThermalSpectrum(t, s, e[idx], left[0, idx]**2, poles, residues, x, y, mass)

    def residual(mass):
        return mass-.25-2*(n-2)*spectrum(mass).x/n

    mass = .25 if n == 2 else brentq(residual, .25, (n-1)/4, xtol=1.e-15)
    return spectrum(mass)
