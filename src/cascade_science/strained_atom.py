"""Finite-temperature charge statistics for two quartets in one moiré cell.

Energies and k_B T ("t") are in meV. Charge x counts electrons relative
to four. The local charging energy is U*x**2/2. Spin and valley are included.
"""
from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


@dataclass(frozen=True)
class State:
    x: float
    free: float
    entropy: float
    variance: float
    mu: float | None
    polarization: float


class Quartets:
    """Splitting 2*d. No hopping or symmetry breaking inside a quartet."""

    def __init__(self, t, u, d):
        if not (np.all(np.isfinite([t, u, d])) and t > 0 and u >= 0 and d >= 0):
            raise ValueError("Require finite t > 0 and U,d >= 0")
        self.t, self.u, self.d = t, u, d
        j, k = np.indices((5, 5)).reshape(2, -1)
        c = np.array([comb(4, i) for i in range(5)])
        self.x = j+k-4
        self.pol = k-j
        self.log_g = np.log(c[j]*c[k])
        self.energy = u*.5*self.x**2-d*self.pol
        self.log_w = self.log_g-self.energy/t

    def _stats(self, mask, mu):
        q = self.x[mask]
        lw = self.log_w[mask]+(0. if mu is None else mu/self.t)*q
        log_z = logsumexp(lw)
        lp = lw-log_z
        w = np.exp(lp)
        w /= w.sum()
        x = float(w@q)
        entropy = float(w@(self.log_g[mask]-lp))
        free = float(w@self.energy[mask]-self.t*entropy)
        return State(x, free, entropy, float(w@(q-x)**2), mu, float(w@self.pol[mask]))

    def canonical(self, x):
        """One isolated cell with given integer charge. No chemical potential."""
        if x not in range(-4, 5):
            raise ValueError("The local charge must be an integer in [-4,4]")
        return self._stats(self.x == x, None)

    def field(self, mu):
        """One cell in exchange with a reservoir at finite mu."""
        if not np.isfinite(mu):
            raise ValueError("The field must be finite")
        return self._stats(slice(None), mu)

    def fixed(self, x):
        """Thermodynamic limit of independent cells at fixed average charge."""
        if abs(x) == 4:
            return self.canonical(x)
        if not -4 < x < 4:
            raise ValueError("Average charge outside [-4,4]")
        if x == 0:
            return self.field(0.)
        # Even if an integer dominates exponentially, equate the two fluxes
        # from *outside* that sector. Never subtract nearly equal float charges.
        q = self.x-x
        keep = q != 0
        lw = self.log_w[keep]+np.log(abs(q[keep]))
        pos = q[keep] > 0

        def imbalance(mu):
            z = lw+mu/self.t*q[keep]
            return logsumexp(z[pos])-logsumexp(z[~pos])

        bound = 4*self.u+self.d+60*self.t
        mu = brentq(imbalance, -bound, bound, xtol=2.e-13)
        return self.field(mu)


def two_sectors(x, t, u, d):
    """Exact potential with only two adjacent charge sectors allowed, -4 < x < 4."""
    lo = int(np.floor(x))
    if lo == x or not -4 < x < 4:
        raise ValueError("A two-sector potential needs noninteger average charge")
    model = Quartets(t, u, d)
    gap = model.canonical(lo+1).free-model.canonical(lo).free
    return gap+t*np.log((x-lo)/(lo+1-x))


def interval_free(t, u, d, exchange=True):
    model = Quartets(t, u, d)
    solve = model.fixed if exchange else model.canonical
    return np.array([solve(x).free for x in range(5)])


def differences(t0, t1, u, d, exchange=True):
    """Maxwell integrals (k_B per cell), from secants, no narrow-peak quadrature."""
    if not t1 > t0:
        raise ValueError("Temperatures must be in ascending order")
    df = interval_free(t1, u, d, exchange)-interval_free(t0, u, d, exchange)
    return -np.diff(df)/(t1-t0)
