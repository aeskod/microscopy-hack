"""Half-filled SU(N) impurity with a single flat bath level at zero per flavor.

The analytic zero-temperature solution and the finite-temperature positive
matrix construction solve the IPT closure. Exact many-body controls live in
exact_impurity.py. All inputs here have a real positive hybridization.
"""
from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from .ipt_reference import atom


@dataclass(frozen=True)
class Prediction:
    mass: float
    pair: float
    charge_energy: float  # X = <(M-N/2)^2>/2
    mixing: float  # Y = <dH/dv>
    curl: float | None  # dX/dv - dY/dU


def _check(n, u, v):
    if n < 2 or n % 2 or min(u, v) <= 0 or not np.isfinite([u, v]).all():
        raise ValueError("Even N >= 2, U and v positive required")


def ground_ipt(n, u, v):
    """Closed scalar root. The parametrization by s avoids an integral over poles."""
    _check(n, u, v)
    t = v/u

    def x(s):
        return (n-1)*s/(2*(2*s+n-2))
    s = brentq(lambda s: s*s-x(s)-16*t*t, .5, 1+4*t+np.sqrt(n), xtol=1.e-15)
    dx = (n-1)*(n-2)/(2*(2*s+n-2)**2)
    ds = 32*t/(2*s-dx)
    trace = -.5*u*x(s)/s
    pair = .25+trace/((n-1)*u)
    energy = n/8+n*trace/(2*u)
    return Prediction(u*u*x(s), pair, energy, -4*n*t/s, n/(4*u)*(16*t/s-ds))


def ground_exact(n, u, v):
    """Exact lowest block at v > 0. All N pairs singly occupied, pseudospin N/2."""
    _check(n, u, v)
    j = np.arange(n+1)
    charge = .5*(j-n/2)**2
    off = np.sqrt(j[1:]*(n-j[:-1]))
    mix = np.diag(off, 1)+np.diag(off, -1)
    e, vec = np.linalg.eigh(np.diag(u*charge)+v*mix)
    psi = vec[:, 0]
    return e[0], (psi**2) @ charge, psi @ mix @ psi


def first_lines(n, u, v):
    """Lowest addition energy and summed addition/removal weight at zero temperature."""
    _check(n, u, v)

    def lowest(count, shift):
        j = np.arange(count+1)
        upper = v*np.sqrt(j[1:]*(count-j[:-1]))
        h = np.diag(.5*u*(j+shift-n/2)**2) + np.diag(upper, 1) + np.diag(upper, -1)
        energies, vectors = np.linalg.eigh(h)
        return energies[0], vectors[:, 0]
    gs, a = lowest(n, 0)
    excited, b = lowest(n-1, 1)
    overlap = (a[:-1]*np.sqrt(1-np.arange(n)/n)) @ b
    exact = (excited-gs, 2*overlap**2)
    c = ground_ipt(n, u, v).mass
    full, difference = np.sqrt(c+16*v*v), np.sqrt(c+4*v*v)
    upper = .5*(full+difference)
    lower = 3*v*v/upper
    approx = (lower, (9*v*v-lower**2)/(upper**2-lower**2))
    return exact, approx


def _peel(h, vector):
    """Rotate the normalized spectral vector to site 0, then separate that site."""
    d = vector/np.linalg.norm(vector)
    d[0] += 1. if d[0] >= 0 else -1.
    q = np.eye(len(d))-(2/(d@d))*np.outer(d, d)
    b = q @ h @ q
    if abs(b[0, 0]) > 1.e-10*max(1., np.linalg.norm(h)):
        raise ArithmeticError("Loss of particle-hole symmetry")
    return b[1:, 1:], b[1:, 0]


def auxiliary(n, beta, u, v):
    """Unit-mass rational S/C with no Matsubara cutoff or small broadening."""
    _check(n, u, v)
    if beta <= 0 or not np.isfinite(beta):
        raise ValueError("Positive finite beta required")
    # Build the three-fold convolution from the two Weiss poles.
    e = np.array([-v, v])
    return symmetric_auxiliary(n, beta, u, e, np.array([.5, .5]))


def symmetric_auxiliary(n, beta, u, e, p):
    """Rational self-energy bath for a normalized symmetric discrete Weiss measure."""
    e, p = np.asarray(e, float), np.asarray(p, float)
    if (e.ndim != 1 or len(e) > 7 or p.shape != e.shape or not np.isfinite([e, p]).all() or
            np.any(p < 0) or abs(p.sum()-1) > 1.e-12 or not np.allclose(e, -e[::-1]) or
            not np.allclose(p, p[::-1]) or min(u, beta) <= 0 or not np.isfinite([u, beta]).all()):
        raise ValueError("Expected a symmetric probability measure and positive scales")
    filled, empty = p*expit(-beta*e), p*expit(beta*e)
    x = (e[:, None, None]+e[None, :, None]-e[None, None, :]).ravel()
    weights = (filled[:, None, None]*filled[None, :, None]*empty[None, None, :]
               + empty[:, None, None]*empty[None, :, None]*filled[None, None, :]).ravel()
    h2, b2 = _peel(np.diag(x), np.sqrt(weights))
    # First Schur step of the atomic propagator gives S_at. Its normalized
    # inverse requires a second Schur step. The two residual baths add.
    poles, lw = atom(beta, u, 0., n)
    h, b = _peel(np.diag(poles), np.exp(.5*lw))
    ha, ba = _peel(h, b)
    k = 1+len(h2)
    aux = np.zeros((k+len(ha), k+len(ha)))
    aux[1:k, 1:k] = h2
    aux[k:, k:] = ha
    aux[0, 1:] = aux[1:, 0] = np.r_[b2, ba]
    return aux


def finite_ipt(n, beta, u, v):
    """Solve for the self-energy mass with exact Fermi statistics at finite temperature."""
    aux = auxiliary(n, beta, u, v)
    h = np.zeros((len(aux)+2, len(aux)+2))
    h[2:, 2:] = aux
    h[0, 1] = h[1, 0] = v

    def thermal(x):
        h[0, 2] = h[2, 0] = u*np.sqrt(x)
        e, vec = np.linalg.eigh(h)
        occ = (vec * expit(-beta*e)) @ vec.T
        if abs(occ[0, 0]-.5) > 1.e-7:
            raise ArithmeticError("Ill-conditioned thermal spectrum")
        return occ[0, 2]*np.sqrt(x), 2*n*occ[0, 1]

    def equation(x):
        return x-(n-1)/4-(n-2)*thermal(x)[0]
    x = brentq(equation, 0., n/4, xtol=1.e-14)
    trace, y = thermal(x)
    return Prediction(x*u*u, .25+trace/(n-1), n/8+n*trace/2, y, None)


def exchange_multiplets(n):
    """Leading eigenvalues -kappa*v^2/U and degeneracies in the M=N/2 manifold."""
    if not isinstance(n, (int, np.integer)) or n % 2 or n < 2:
        raise ValueError("Even N >= 2 required")
    states = {}
    for k in range(n+1):
        for doubles in range(n-k+1):
            magnetization2 = n-2*doubles-k
            choices = comb(n, k)*comb(n-k, doubles)
            for level in range(k//2+1):
                spin2 = k-2*level
                if abs(magnetization2) <= spin2:
                    copies = comb(k, level)-(comb(k, level-1) if level else 0)
                    kappa = spin2*(spin2+2)-magnetization2**2
                    states[kappa] = states.get(kappa, 0)+choices*copies
    if sum(states.values()) != comb(n, n//2)*2**n:
        raise ArithmeticError("Missing charge sectors")
    return states


def exchange(n, xi):
    """Limits of X/t^2, Y/t as t -> 0 with beta*v^2/U fixed at xi > 0.

    xi=0 denotes the right limit taken after this scaling, not beta=0.
    Returns the exact and IPT pairs in that order.
    """
    if not np.isfinite(xi) or xi < 0:
        raise ValueError("Require a nonnegative finite exchange variable")
    degeneracies = exchange_multiplets(n)
    k, g = np.asarray(sorted(degeneracies.items()), float).T
    weights = g*np.exp(xi*(k-k.max()))
    exact = weights @ k / weights.sum()
    low = np.tanh(3*xi)
    return (exact, -2*exact), (5+3*low, -2*n*(1+3*low))
