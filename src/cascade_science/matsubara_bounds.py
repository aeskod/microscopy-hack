"""Necessary SU(8) impurity conditions from finitely many imaginary frequencies.

Input G and the dynamical part of Sigma are per flavor. The unobserved tail
is bounded, not extrapolated. No supplied occupation or double occupancy.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import zeta

from .spectral_bounds import pair_headroom


@dataclass(frozen=True)
class Enclosure:
    reason: str
    n_min: float
    n_max: float
    s_min: float
    s_max: float
    trace_min: float
    trace_max: float
    margin_max: float


def enclose(green, sigma, beta, u, mu_f, variance, eg=0., es=0., emu=0.):
    """Assume complex disk radii eg and es per frequency, absolute error emu in mu_f.

    variance denotes the mass of the hybridization function, not a variance
    of measured samples. The result is conservative in exact arithmetic.
    """
    g, s = np.asarray(green), np.asarray(sigma)
    if (g.ndim != 1 or not len(g) or g.shape != s.shape or not np.isfinite([g, s]).all()
            or min(beta, u) <= 0 or min(variance, eg, es, emu) < 0
            or not np.isfinite([beta, u, mu_f, variance, eg, es, emu]).all()):
        raise ValueError("Invalid Matsubara pair or model parameters")
    size = len(g)
    omega = (np.arange(size)+.5)*(2*np.pi/beta)
    tail2, tail3 = (2/beta * (beta/(2*np.pi))**r * zeta(r, size+.5) for r in (2, 3))
    # Padding guards comparisons close to zero. This is floating-point
    # evaluation of analytic bounds, not outward-rounded interval arithmetic.
    a = float(max(0., np.max(-omega*(g.imag+eg))-1e-11))
    b = float(max(0., np.max(-omega*(s.imag+es))-1e-9))
    h = 7*u
    cap = h**2/4
    left, right = 0., 1.
    occ = .5 + (2/beta)*np.sum(g.real)
    tr = (2/beta)*np.sum((s*g).real)
    err = (2/beta)*(es*abs(g).sum() + eg*abs(s).sum() + len(g)*eg*es) + 1e-10
    reason = ""
    for _ in range(12):
        # Bound both real parts of the unmeasured tail by Cauchy-Schwarz.
        r = np.sqrt(max(0., 1-a)*max(0., cap-b)*max(0., cap))
        low, high = tr-err-cap*tail2, tr+err+(-a*b+r)*tail2
        if a > 1 or b > cap or low > high:
            reason = "spectral_mass"
            break
        # m1 = 7U(n-1/2)-mu_f. In this form the unknown n can be isolated.
        m1 = max(abs(h*(x-.5)-mu_f) for x in (left, right))+emu
        m2 = m1*m1 + variance + cap
        center = occ+tail2*(mu_f+h/2)
        width = 2*size*eg/beta + tail2*emu + .5*tail3*m2 + 1e-11
        left, right = max(left, (center-width)/(1+h*tail2)), min(right, (center+width)/(1+h*tail2))
        if left > right:
            reason = "occupation"
            break
        best = min(right, max(.5, left))
        # The same equation of motion relates the unknown mass to Tr Sigma G.
        cap = min(cap, 7*u*u*best*(1-best)+6*u*high+1e-8)
    if not reason and b > cap:
        reason = "moment"
    if reason:
        return Enclosure(reason, left, right, b, cap, low, high, float("nan"))
    upper = float(pair_headroom((left+right)/2, (right-left)/2)) + high/h
    if upper < -1e-10:
        reason = "pair"
    return Enclosure(reason, left, right, b, cap, low, high, upper)
