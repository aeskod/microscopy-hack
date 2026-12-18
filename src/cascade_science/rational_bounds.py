"""A rational witness for the impossibility of a causal equilibrium completion.

Only arithmetic on the finite input centers is certified. This does not prove
convergence of the numerical scheme generating them. All bounds are outward.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt

G = 2**50
S = 2**30
PAD = 10**14


def below(x):
    return F((x*PAD).__floor__(), PAD)


def above(x):
    return -below(-x)


def sqrt_upper(x):
    if x < 0:
        raise ValueError("Negative argument")
    return F(isqrt(int(x*PAD**2))+1, PAD)


@lru_cache
def pi_bounds():
    # Machin's identity and the alternating series remainder. Even number of terms.
    def bracket(q, n=18):
        lo = sum(F((-1)**k, (2*k+1)*q**(2*k+1)) for k in range(n))
        return lo, lo+F(1, (2*n+1)*q**(2*n+1))
    a, b = bracket(5)
    c, d = bracket(239)
    return below(16*a-4*d), above(16*b-4*c)


@lru_cache
def tails(size, beta):
    """Integral test on the decreasing positive series over omitted frequencies."""
    lo, hi = pi_bounds()
    t = size+F(1, 2)
    lower = beta/(2*hi**2*t)
    upper = beta/(2*lo**2)*(1/t+1/t**2)
    third = beta**2/(4*lo**3)*(1/(2*t**2)+1/t**3)
    return below(lower), above(upper), above(third)


def integers(g, s):
    """Sufficient statistics for the witness, with dyadic data centers."""
    import numpy as np
    if not len(g) or len(g) != len(s) or not np.isfinite([g, s]).all():
        raise ValueError("Require paired finite complex centers")
    occ = tr = ga = sa = 0
    for a, b in zip(g, s, strict=True):
        # Multiplication by a power of two is exact for the bounded inputs.
        gr, gi = round(float(a.real)*G), round(float(a.imag)*G)
        sr, si = round(float(b.real)*S), round(float(b.imag)*S)
        occ += gr
        tr += gr*sr-gi*si
        ga += abs(gr)+abs(gi)
        sa += abs(sr)+abs(si)
    return dict(size=len(g), occ=occ, tr=tr, ga=ga, sa=sa, gi=gi, si=si)


def available(left, right):
    # Exact maximum of n^2 - Dmin(n) on the closed interval.
    points = [left, right]+[F(k, 8) for k in range(9) if left <= F(k, 8) <= right]
    return max(x*x-int(8*x)*(16*x-int(8*x)-1)/56 for x in points)


def certify(data, beta, u, mu_f, variance_upper=10000, eg=F(1, 10**6),
            es=F(1, 100), emu=F(1, 100)):
    """Return a reason and upper margin in units of 1e-14. Inputs are exact rationals."""
    beta, u, mu_f = F(beta), F(u), F(mu_f)
    if min(beta, u) <= 0 or min(eg, es, emu, variance_upper) < 0 or data["size"] < 1:
        raise ValueError("Invalid problem or radii")
    # Enlarge complex error disks to include rounding of both coordinates.
    eg, es, emu = F(eg)+F(1, G), F(es)+F(1, S), F(emu)
    size = data["size"]
    tmin, tmax, t3 = tails(size, beta)
    min_omega = (2*size-1)*pi_bounds()[0]/beta
    a = max(F(0), below(min_omega*(-F(data["gi"], G)-eg)))
    b = max(F(0), below(min_omega*(-F(data["si"], S)-es)))
    partial = F(1, 2)+2*F(data["occ"], G)/beta
    tr = 2*F(data["tr"], G*S)/beta
    err = 2*(es*F(data["ga"], G)+eg*F(data["sa"], S)+size*eg*es)/beta
    h = 7*u
    # Tr(Sigma_dyn G) <= 0 from the Fermi secant. Hence mass <= 7 U^2/4.
    cap, left, right = 7*u*u/4, F(0), F(1)
    for _ in range(8):
        if a > 1 or b > cap:
            return "mass", None
        # At any omitted frequency, |omega Re F|^2 <= q*(mass-q).
        qa, qb = max(a, F(1, 2)), max(b, cap/2)
        r = sqrt_upper(qa*(1-qa)*qb*(cap-qb))
        k = -a*b+r
        top = min(F(0), above(tr+err+max(tmin*k, tmax*k)))
        m1 = max(abs(h*(x-F(1, 2))-mu_f) for x in (left, right))+emu
        width = 2*size*eg/beta + emu*tmax + (m1*m1+cap+variance_upper)*t3/2
        # Linear fractional functions in the positive tail sum are monotone or constant.
        lo = min((partial-width+t*(mu_f+h/2))/(1+t*h) for t in (tmin, tmax))
        hi = max((partial+width+t*(mu_f+h/2))/(1+t*h) for t in (tmin, tmax))
        left, right = max(left, below(lo)), min(right, above(hi))
        if left > right:
            return "occupation", None
        p = min(right, max(F(1, 2), left))
        cap = min(cap, above(7*u*u*p*(1-p)+6*u*top))
    if b > cap:
        return "mass", None
    upper = int(above(available(left, right)+top/h)*PAD)
    return ("pair" if upper < 0 else ""), upper
