"""Bounds on an exact impurity from two rational hybridizations.

The comparison is entirely in the time interval [0,beta]. In particular,
there is no tail fit, frequency cutoff, quadrature or analytic continuation.
The squared weighted distances are enclosed by integer arithmetic.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt

from .ipt_box import I, ONE, SCALE, ZERO, exp_interval


def measure(pairs):
    """Merge coincident poles of a positive measure, preserving decimal values."""
    masses = defaultdict(Q)
    for x, mass in pairs:
        x, mass = Q(x), Q(mass)
        if mass < 0:
            raise ValueError("Negative mass")
        masses[x] += mass
    return tuple(sorted((x, w) for x, w in masses.items() if w))


@lru_cache(maxsize=8192)
def occupation(t):
    """Enclose f(t)=1/(exp(t)+1) even far outside the band."""
    if not t:
        return ONE/2
    if t < 0:
        return ONE-occupation(-t)
    if t > 224:
        return I(0, 1)
    h = exp_interval(I.of(-t))
    return h/(1+h)


def gram(s, f, g):
    """Integrals of K_x*K_y against 1 and t*(1-t) on the unit interval.

    s=beta*(x+y), f=f(beta*x), g=f(beta*y). Near s=0 use Taylor
    coefficients of the integral before taking any divided differences.
    """
    left = (1-f)*(1-g)
    if not s:
        return left, left/6
    if abs(s) <= Q(1, 64):
        arg = I.of(-s)
        term, a, b = ONE, ONE, ONE/6
        for k in range(1, 21):
            term = term*arg/k
            a += term/(k+1)
            b += term/((k+2)*(k+3))
        # e^(1/64) * (1/64)^21/21! < 2^-188
        err = I(-(SCALE >> 188), SCALE >> 188)
        return left*(a+err), left*(b+err)
    right = f*g
    inv = I.of(1/s)
    plain = (left-right)*inv
    return plain, (left+right-2*plain)*inv*inv


def squared(beta, first, second):
    """Enclose the two quadratic forms of the signed difference."""
    beta = Q(beta)
    if beta <= 0:
        raise ValueError("Expected a strictly positive inverse temperature")
    h = defaultdict(Q)
    for sign, batch in ((1, first), (-1, second)):
        for x, w in measure(batch):
            h[beta*x] += sign*w
    modes = [(x, occupation(x), I.of(w)) for x, w in sorted(h.items()) if w]
    a = b = ZERO
    for i, (x, f, v) in enumerate(modes):
        for j in range(i+1):
            y, g, w = modes[j]
            pv, pw = gram(x+y, f, g)
            t = v*w*(1 if i == j else 2)
            a += t*pv
            b += t*pw
    if a.b < 0 or b.b < 0:
        raise ArithmeticError("Negative upper bound for a squared norm")
    return a, b


def ceil_sqrt(q, factor=10**18):
    if q < 0:
        raise ValueError("Negative radicand")
    scaled = q*factor**2
    root = isqrt(scaled.numerator//scaled.denominator)
    return Q(root+int(root*root < scaled), factor)


@dataclass(frozen=True)
class Bound:
    ordinary: Q
    weighted: Q
    exponent: int
    charge: Q
    matsubara: Q


def distance(beta, first, second, flavors=8):
    """L1, filling (per flavor), and Green function error on all Matsubara points."""
    if type(flavors) is not int or flavors < 1:
        raise ValueError("Expected a positive number of components")
    beta = Q(beta)
    a, b = squared(beta, first, second)
    best = beta**2*Q(a.b, SCALE)
    base = ceil_sqrt(best)
    exponent = 0
    # Cauchy-Schwarz with (t+d)(1-t+d), d=1/(2^k-1).
    # Integral of its inverse = 2*k*log(2)/(1+2*d); log(2)<0.694.
    for k in range(1, 65):
        d = Q(1, 2**k-1)
        value = beta**2*Q(b.b+a.b*d*(1+d), SCALE)*Q(1388*k, 1000)/(1+2*d)
        if value < best:
            best, exponent = value, k
    l1 = ceil_sqrt(best)
    return Bound(base, l1, exponent, flavors*beta*l1, 2*flavors*beta**2*l1)
