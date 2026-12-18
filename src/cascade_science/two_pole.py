"""Interpolate a physical hybridization at two points and solve that discrete bath.

Energies in meV, inverse temperature in 1/meV. This does not assume that
the interpolant approximates other observables of the continuous bath.
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, least_squares
from scipy.special import expit

from .ipt_reference import atom, discrete_second, interpolate, moment, pair_min
from .three_site import solve


@dataclass(frozen=True)
class Bath:
    energy: np.ndarray
    weight: np.ndarray  # v_j²
    condition: float | None = None

    def __post_init__(self):
        if (np.shape(self.energy) != (2,) or np.shape(self.weight) != (2,) or
                not np.isfinite([self.energy, self.weight]).all() or min(self.weight) < 0 or
                sum(self.weight) <= 0):
            raise ValueError("Two real levels and nonnegative nonzero spectral mass required")

    def delta(self, z):
        return (1/(np.asarray(z, complex)[..., None]-self.energy)) @ self.weight

    def chain(self):
        v2 = np.sum(self.weight)
        c = np.dot(self.energy, self.weight)/v2
        return np.sqrt(v2), c, self.energy.sum()-c, abs(self.energy[1]-self.energy[0])*np.sqrt(
            self.weight[0]*self.weight[1])/v2


def compress(z, delta):
    """Ritz projection onto the two contact resolvents of the bath."""
    z, d = np.asarray(z, complex), np.asarray(delta, complex)
    if (z.shape != (2,) or d.shape != (2,) or not np.isfinite([z, d]).all()
            or z[0] == z[1] or min(z.imag) <= 0 or max(d.imag) >= 0):
        raise ValueError("Two distinct upper-half-plane points and retarded data required")
    p = (d[:, None]-d.conj())/(z.conj()-z[:, None])
    h = z[:, None]*p-d.conj()
    values = np.linalg.eigvalsh(p)
    if values[0] < 1.e-12*values[-1]:
        raise ValueError("Indefinite or numerically singular resolvent Gram matrix")
    energy, vec = eigh((h+h.conj().T)/2, p)
    b = Bath(energy, abs(vec.conj().T @ d)**2, values[-1]/values[0])
    if not np.allclose(b.delta(z), d, atol=1.e-9, rtol=1.e-10):
        raise ArithmeticError("Projection does not interpolate its inputs")
    return b


def separate(h, v):
    """One Schur step for a normalized spectral vector, without assuming PH symmetry."""
    scale = np.linalg.norm(v)
    if scale < 1.e-100:
        raise ArithmeticError("Underflow in the atomic reference")
    x = v/scale
    x[0] += 1. if x[0] >= 0 else -1.
    q = np.eye(len(x))-2*np.outer(x, x)/(x @ x)
    a = q @ h @ q.T
    return a[0, 0], a[1:, 1:], a[1:, 0]


@dataclass(frozen=True)
class Exact:
    n: float
    pair: float
    order: float
    log_z: float
    energy: np.ndarray
    weight: np.ndarray

    def green(self, z):
        z = np.asarray(z, complex)
        out = np.empty(z.size, complex)
        step = max(1, 262144//len(self.weight))
        for i in range(0, z.size, step):
            out[i:i+step] = (1/(z.ravel()[i:i+step, None]-self.energy)) @ self.weight
        return out.reshape(z.shape)[()]


@dataclass(frozen=True)
class Update:
    n: float  # target used for Hartree and Weiss charge
    c: float  # mass in units of U²
    mt: float
    new_n: float
    new_c: float
    pair: float
    aux: np.ndarray
    u: float

    @property
    def residual(self):
        return np.array([self.new_n-self.n, self.new_c-self.c])

    def sigma(self, z):
        e, v = np.linalg.eigh(self.aux)
        return (1/(np.asarray(z, complex)[..., None]-e)) @ (self.c*self.u**2*v[0]**2)


@dataclass(frozen=True)
class Problem:
    flavors: int
    beta: float
    u: float
    mu: float  # local mu_f, centered at PH
    bath: Bath
    shift: float = 0.  # common shift in the atomic and auxiliary reference

    def __post_init__(self):
        if (self.flavors not in (2, 4, 6, 8) or not np.isfinite([self.beta, self.u, self.mu, self.shift]).all()
                or self.beta <= 0 or self.u <= 0):
            raise ValueError("Invalid problem")

    def exact(self, representation="gt"):
        v, e0, e1, hop = self.bath.chain()
        n, u = self.flavors, self.u
        t = v/u
        s = solve(n, self.beta*u*t*t, hop/(u*t*t), t, representation,
                  fields=(self.mu/u, e0/u, e1/u))
        pair = (2*s.x+n*(n-1)*s.nf-n*n/4)/(n*(n-1))
        order = -.5*self.beta*v*s.y
        return Exact(s.nf, pair, order, s.log_z, u*s.poles, s.weights)

    def weiss(self, n):
        """Return relative auxiliary level and its complete three-line measure."""
        if not 0 < n < 1:
            raise ValueError("Interior occupations required")
        h = np.diag(np.r_[0., self.bath.energy])
        h[0, 1:] = h[1:, 0] = np.sqrt(self.bath.weight)

        def levels(mt):
            h[0, 0] = -mt
            e, v = np.linalg.eigh(h)
            return e, v[0]**2

        def residual(mt):
            e, p = levels(mt)
            return p @ expit(-self.beta*e)-n
        limit = 100*(np.max(abs(h))+1/self.beta+1)
        while residual(-limit) > 0 or residual(limit) < 0:
            if limit > 1.e10:
                raise ArithmeticError("Could not bracket Weiss occupation")
            limit *= 10
        mt = brentq(residual, -limit, limit, xtol=1.e-12)
        return mt, *levels(mt)

    @cached_property
    def atom_bath(self):
        e, lw = atom(self.beta, self.u, self.mu+self.shift, self.flavors)
        _, h, v = separate(np.diag(e), np.exp(.5*lw))
        return separate(h, v)

    def auxiliary(self, n):
        mt, e, w = self.weiss(n)
        f, g = w*expit(-self.beta*e), w*expit(self.beta*e)
        pole = (e[:, None, None]+e[None, :, None]-e[None, None, :]).ravel()
        p = (f[:, None, None]*f[None, :, None]*g[None, None, :]
             + g[:, None, None]*g[None, :, None]*f[None, None, :]).ravel()
        e2, h2, v2 = separate(np.diag(pole), np.sqrt(p))
        ea, ha, va = self.atom_bath
        j = 1+len(h2)
        h = np.zeros((j+len(ha), j+len(ha)))
        h[0, 0] = e2+mt+self.shift+ea
        h[1:j, 1:j] = h2
        h[j:, j:] = ha
        h[0, 1:] = h[1:, 0] = np.r_[v2, va]
        return mt, h

    def update(self, n, c):
        if not 0 < n < 1 or not np.isfinite(c) or c < 0:
            raise ValueError("Invalid occupation or self-energy mass")
        mt, aux = self.auxiliary(n)
        h = np.zeros((len(aux)+3, len(aux)+3))
        h[3:, 3:] = aux
        h[0, 0] = (self.flavors-1)*self.u*(n-.5)-self.mu
        h[1:3, 1:3] = np.diag(self.bath.energy)
        h[0, 1:3] = h[1:3, 0] = np.sqrt(self.bath.weight)
        h[0, 3] = h[3, 0] = np.sqrt(c)*self.u
        e, v = np.linalg.eigh(h)
        row = (v[0]*expit(-self.beta*e)) @ v.T
        pair = n*n+np.sqrt(c)*row[3]/(self.flavors-1)
        return Update(n, c, mt, row[0], moment(n, pair, 1., self.flavors), pair, aux, self.u)

    def direct(self, z, n, pair):
        mt, poles, p = self.weiss(n)
        s = discrete_second(z, self.beta, self.u, poles, p, self.flavors)
        return interpolate(z, s, self.beta, self.u, self.mu+self.shift, mt+self.shift, n,
                           pair, n, self.flavors)

    def check(self, ref, z):
        """Both formulas for IPT evaluated on exact equal-time data."""
        n, d, u, m = ref.n, ref.pair, self.u, self.flavors
        exact = z+self.mu-(m-1)*u*(n-.5)-self.bath.delta(z)-1/ref.green(z)
        step = self.update(n, moment(n, d, 1., m))
        trial, direct = step.sigma(z), self.direct(z, n, d)
        return dict(n=n, pair=d, margin=d-pair_min(n, m), order=ref.order, dn=step.new_n-n,
                    dD=step.pair-d, s0_re=exact[0].real, s0_im=exact[0].imag,
                    approx_re=trial[0].real, approx_im=trial[0].imag,
                    diff=abs(trial[0]-exact[0]), diff_max=max(abs(trial-exact)),
                    formula_error=max(abs(trial-direct)))

    def fixed(self, start, limit=120):
        """Seek simultaneous IPT constraints, reporting residuals even at failed minima."""
        def residual(x):
            return self.update(*x).residual
        result = least_squares(residual, start, bounds=([1.e-6, 1.e-9], [1-1.e-6, (self.flavors-1)**2/4]),
                               max_nfev=limit, xtol=1.e-12, gtol=1.e-12, ftol=1.e-12)
        return self.update(*result.x), result.nfev
