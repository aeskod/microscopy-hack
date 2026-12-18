"""Zero-temperature symmetric SU(N) impurity, one bath level at zero per flavor.

Expansion in t = v/U. The explicit extra pair matches leading satellite,
low-energy and charge fluctuations. It is not a solver for a continuous bath.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Spectrum:
    # Energies in units of U, weights of each particle-hole pair added together.
    e: np.ndarray
    w: np.ndarray
    x: float  # X
    y: float  # Y
    c: float  # C / U^2

    def green(self, z):
        z = np.asarray(z, complex)
        return (z[..., None]/(z[..., None]**2-self.e**2)) @ self.w

    def balance(self, n, t):
        return dict(norm=self.w.sum()-1, second=self.w @ (self.e**2)-t*t-self.c,
                    hybrid=self.y+n*t*(self.w @ (1/self.e)),
                    equal=self.x-(n/8-n*(self.w @ self.e)/4-t*self.y/4),
                    centered=self.w @ (self.e-.5)**2-t*t-t*self.y/n-2*self.x)


def check(n, t):
    if not isinstance(n, (int, np.integer)) or n % 2 or n < 2 or not np.isfinite(t) or t <= 0:
        raise ValueError("Even N >= 2 and t > 0 required")


def exact(n, t):
    """All lines accessible from the exact ground state, using two symmetric sectors."""
    check(n, t)
    m = n//2
    j = np.arange(n+1)
    off = np.sqrt((j[:-1]+1)*(n-j[:-1]))
    mix = np.diag(off, 1)+np.diag(off, -1)
    charge = .5*(j-m)**2
    energies, vec = np.linalg.eigh(np.diag(charge)+t*mix)
    gs = vec[:, 0]
    x, y = gs**2 @ charge, gs @ mix @ gs
    link = t*np.sqrt((j[1:-1])*(n-j[1:-1]))
    add = np.diag(.5*(j[:-1]+1-m)**2)+np.diag(link, 1)+np.diag(link, -1)
    e, vec = np.linalg.eigh(add)
    e -= energies[0]
    weights = 2*(vec.T @ (gs[:-1]*np.sqrt(1-j[:-1]/n)))**2
    if e[0] <= 0:
        raise ArithmeticError("Unresolved exchange splitting")
    return Spectrum(e, weights, x, y, .25+2*(n-2)/n*x)


def prediction(n, t, method="satellite"):
    """Solve the moment constraint for a positive rational self-energy.

    'stock' is the analytic PH continuous IPT, 'shift' modifies only the low
    pair. A nonpositive central residue or an unbracketed branch is rejected.
    """
    check(n, t)
    if method not in ("stock", "shift", "satellite"):
        raise ValueError("Unknown method")
    a = 3 if method == "stock" else n+1
    fraction = (25/16*(n*n-4) if method == "satellite" else 0.)*t*t

    def spectrum(c):
        # H/U = [[0,B],[B^T,0]], first left state f, first right state bath b.
        # The physical Green function has residues |left[0,j]|^2 / 2 at +/- e_j.
        g, l = np.sqrt(c-fraction), np.sqrt(fraction)
        b = np.array([[t, g, l], [0., a*t, 0.], [0., 0., 2.]])
        if not fraction:
            b = b[:2, :2]
        left, e, vt = np.linalg.svd(b)
        q = left @ vt
        y = -n*q[0, 0]
        x = n/8-n*(b[0, 1:] @ q[0, 1:])/4
        index = np.argsort(e)
        return Spectrum(e[index], left[0, index]**2, x, y, c)

    def residual(c):
        return c-.25-2*(n-2)/n*spectrum(c).x

    if n == 2:
        return spectrum(.25)
    upper = (n-1)/4
    lo = max(.25, fraction)
    if lo >= upper or residual(lo) > 1.e-13 or residual(upper) < 0:
        raise ValueError("Outside the positive small-t branch")
    c = brentq(residual, lo, upper, xtol=1.e-15)
    if c <= fraction:
        raise ValueError("Central pole has no weight")
    return spectrum(c)
