"""Finite Jacobi chain of the SU(N) atom and the precise action of b_func's eta.

No numerical determinants, subtraction of two inverse propagators or shell
threshold. The sums over subsets are small for N=8. All energies are in meV.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.special import logsumexp

from .ipt_reference import atom


@lru_cache(maxsize=12)
def vandermonde(n):
    rows = []
    for k in range(1, n+1):
        ix = np.array(list(combinations(range(n), k)))
        i, j = np.triu_indices(k, 1)
        delta = 2*np.sum(np.log(ix[:, j]-ix[:, i]), axis=1)
        rows.append((ix, delta, ix.sum(axis=1)))
    return rows


@dataclass(frozen=True)
class Chain:
    diagonal: np.ndarray
    squares: np.ndarray

    @classmethod
    def build(cls, beta, u, mu, flavors=8):
        """Hankel minors from positive Cauchy-Binet sums with log Boltzmann weights."""
        if (type(flavors) is not int or not 2 <= flavors <= 12
                or not np.isfinite([beta, u, mu]).all() or beta <= 0 or u <= 0):
            raise ValueError("Require a finite interacting SU(N) atom with 2 to 12 flavors")
        _, lw = atom(beta, u, mu, flavors)
        logs = [0.]
        traces = [0.]
        for ix, delta, total in vandermonde(flavors):
            level = delta+lw[ix].sum(axis=1)
            w = np.exp(level-level.max())
            logs.append(logsumexp(level))
            traces.append(w@total/w.sum())
        # Use equally spaced pole indices to avoid subtracting large powers of mu.
        a = u*(np.diff(traces)-.5*(flavors-1))-mu
        b = u**2*np.exp(np.diff(logs, 2))
        if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(b < 0):
            raise ArithmeticError("Invalid recurrence coefficients")
        return cls(a, b)

    @property
    def mass(self):
        return self.squares[0]

    @property
    def bath_mass(self):
        return self.squares[1] if len(self.squares) > 1 else 0.

    def bath(self, z):
        """Second Schur complement of the atomic Green function, external eta excluded."""
        z = np.asarray(z, complex)
        if np.any(z.imag <= 0):
            raise ValueError("Expected arguments strictly above the real axis")
        v = np.zeros_like(z)
        for k in range(len(self.diagonal)-1, 1, -1):
            v = self.squares[k-1]/(z-self.diagonal[k]-v)
        return v

    def inverse(self, z):
        return z-self.diagonal[1]-self.bath(z)

    def green(self, z):
        return 1/(z-self.diagonal[0]-self.mass/self.inverse(z))

    def correction(self, z, aux, eta):
        """Value of -q*b, with q=(N-1)*U^2*n0*(1-n0)."""
        if not np.isfinite([aux, eta]).all() or eta < 0:
            raise ValueError("Require a nonnegative atomic broadening")
        return -(self.diagonal[1]+aux)-self.bath(z+1j*eta)

    def drift(self, z, eta):
        """Compute Delta(z+i eta)-Delta(z) with no subtraction of close complex values."""
        z = np.asarray(z, complex)
        if not np.isfinite(eta) or eta < 0 or np.any(z.imag <= 0):
            raise ValueError("Expected a positive height and a nonnegative broadening")
        v = np.zeros_like(z)
        change = np.zeros_like(z)
        for k in range(len(self.diagonal)-1, 1, -1):
            d = z-self.diagonal[k]-v
            v = self.squares[k-1]/d
            change = v*(change-1j*eta)/(d+1j*eta-change)
        return change
