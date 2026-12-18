"""Finite-frequency projection of the SU(8) composite fermion onto local charge sectors.

Numerical optimization only proposes a direction. The decision uses interval
arithmetic and exact tridiagonal principal minors. No assumptions are made
about the high moments of the bath.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import comb

import numpy as np
from scipy.optimize import minimize

from .charge_moments import certify, unpack
from .ipt_box import I, SCALE, ONE, ZERO
from .ipt_exclusion import square


@dataclass(frozen=True)
class Problem:
    n: I
    mu: I
    u: I
    cap: I
    mass: I
    raw: tuple
    data: list


def setup(w, tolerances):
    beta, mu, interaction = (Q(w[k]) for k in ("beta", "mf", "u"))
    eg, es, em = map(Q, tolerances)
    result = certify(w["data"], beta, interaction, eg, es, mu_f=mu, emu=em, variance=w["cap"])
    prefix = unpack(w["data"], I.of(beta), I.of(interaction), eg, es)
    n, c = result["n"], result["mass"]
    h = 7*(n-ONE/2)
    # q=M−4.  E[Z³|M] = 5 q³/8 + 23 q/32, Z=Q−7/2.
    first = 8*n-4
    second = (c+square(h)-ONE/4)*4/3
    third = (result["skew"]+3*h*c+square(h)*h-23*first/32)*8/5
    raw = (2*result["dg"], 2*(result["ds"]+h*result["dg"]), first, second, third)
    return Problem(n, I.of(mu-em, mu+em), I.of(interaction), I.of(w["cap"]), c, raw, prefix.data)


def center(x):
    return (x.a+x.b)/(2*SCALE)


def matrices():
    p, r = np.zeros((9, 8)), np.zeros((9, 7))
    for m in range(9):
        for j in range(8):
            if 0 <= m-j <= 1:
                p[m, j] = comb(7, j)/comb(8, m)
            if j < 7 and 0 <= m-j <= 2:
                r[m, j] = comb(2, m-j)*comb(6, j)/comb(8, m)
    h = np.zeros((8, 8))
    for j in range(8):
        h[j, j] = 7
        if j:
            h[j, j-1] = -j
        if j < 7:
            h[j, j+1] = j-7
    return p, r, h


P, R, H = matrices()
Z = np.arange(8)-3.5
SHELLS = (np.arange(9)[:, None]-4.)**np.arange(1, 4)
DIFF = np.diff(np.eye(8), axis=0)
EDGE = np.column_stack([np.ones(8), Z])
IND = np.arange(8)


def estimate(p, i, *, iterations=90, alpha=1):
    """Maximize a soft minimum eigenvalue, with a penalty for input intervals."""
    u, mu, mass = map(center, (p.u, p.mu, p.cap))
    w = center(p.data[i].w)
    x = Z+3.5-7*center(p.n)
    bare = Z-mu/u
    # All costs divided by U², all trial operators and hopping multipliers by U.
    if type(alpha) is not int or not 1 <= alpha <= 256:
        raise ValueError("Require an integer weight between 1 and 256")
    cost = 1+(1+alpha)*((u*bare)**2+mass)/w**2
    diff = 49*(1+1/alpha)*mass/w**2
    scale = np.array([u, u, 1., 1., 1.])
    raw = np.array(list(map(center, p.raw)))/scale
    rad = np.array([(v.b-v.a)/(2*SCALE) for v in p.raw])/scale
    factor = np.sqrt((8-IND)*(1+IND)*mass)/(8*u)

    def value(par, smooth):
        a, lam, phi = par[:8], par[8:10], par[10:]
        da = DIFF@a
        diag = P@(2*x*bare*a-cost*a*a)-diff*(R@(da*da))-SHELLS@phi
        off = factor*(H@a-EDGE@lam)
        h = np.diag(diag)+np.diag(off, 1)+np.diag(off, -1)
        e, v = np.linalg.eigh(h)
        coeff = np.exp((e[0]-e)/smooth)
        cov = (v*(coeff/coeff.sum()))@v.T
        y, z = cov.diagonal(), 2*factor*cov.diagonal(offset=1)
        grad = np.empty_like(par)
        grad[:8] = 2*((x*bare-cost*a)*(P.T@y)-diff*(DIFF.T@(da*(R.T@y))))+H.T@z
        grad[8:10] = -EDGE.T@z
        grad[10:] = -SHELLS.T@y
        length = np.sqrt(par[8:]**2+1.e-12)
        grad[8:] += raw-rad*par[8:]/length
        result = e[0]-smooth*np.log(coeff.sum())+par[8:]@raw-length@rad
        return -result, -grad

    seed = np.r_[np.clip(x*bare, -8, 8), np.zeros(5)]
    limits = [(-12, 12)]*8+[(-36, 36)]*2+[(-12, 12)]*3
    best = None
    if alpha != 1:
        limits = [(-36, 36)]*8+[(-48, 48)]*2+[(-24, 24)]*3
    for smooth in ((.02, .0002) if alpha == 1 else (.01, .0005, .00001)):
        fit = minimize(value, seed, args=(smooth,), jac=True, bounds=limits, method="L-BFGS-B",
                       options=dict(maxiter=iterations, maxls=40, ftol=1.e-11))
        seed = fit.x
        score = -value(seed, 1.e-9)[0]
        if best is None or score > best[0]:
            best = score, seed.copy()
    values = best[1]*np.r_[np.full(10, u), np.full(3, u*u)]
    return [round(float(v)*(1 << 20)) for v in values]


def conditional(arr, k, m):
    """Hypergeometric average over k specified spectator flavors."""
    count = comb(8, m)
    result = ZERO
    for j in range(max(0, m+k-8), min(k, m)+1):
        result += arr[j]*(comb(k, j)*comb(8-k, m-j))
    return result/count


def form(p, i, witness, *, alpha=1):
    if (len(witness) != 13 or any(type(v) is not int or abs(v) > 1 << 54 for v in witness)
            or not 0 <= i < len(p.data) or type(alpha) is not int or not 1 <= alpha <= 256):
        raise ValueError("Invalid trial operator")
    scaled = [I.of(Q(x, 1 << 20)) for x in witness]
    a, lam, phi = scaled[:8], scaled[8:10], scaled[10:]
    entry = p.data[i]
    w2 = square(entry.w)
    measured = w2*(p.mass+entry.w*entry.composite.im)
    rhs = sum((x*y for x, y in zip(lam+phi, p.raw, strict=True)), ZERO)
    diag, diff, off2 = [], [], []
    for j in range(8):
        z = I.of(j)-7*ONE/2
        x, bare = j-7*p.n, z*p.u-p.mu
        diag.append(2*x*bare*a[j]-square(a[j])*(1+(1+alpha)*(square(bare)+p.cap)/w2))
        h = 7*a[j]-lam[0]-lam[1]*z
        if j:
            h -= j*a[j-1]
        if j < 7:
            h -= (7-j)*a[j+1]
            diff.append(49*(1+alpha)*p.cap*square(a[j+1]-a[j])/alpha/w2)
        off2.append((8-j)*(j+1)*p.cap*square(h)/64)
    values = []
    for m in range(9):
        z = m-4
        poly = z*(phi[0]+z*(phi[1]+z*phi[2]))
        values.append(conditional(diag, 7, m)-conditional(diff, 6, m)-poly+rhs-measured)
    return values, off2, measured


def positive(diag, off2, shift=0):
    """Test strict positivity by Sylvester's criterion on a lower comparison form.

    The nth determinant uses the common denominator SCALE**n. Negative
    off-diagonals of maximal magnitude are worst on nonnegative amplitudes.
    """
    if len(diag) != 9 or len(off2) != 8 or type(shift) is not int:
        raise ValueError("Invalid tridiagonal form")
    prev, cur = 1, diag[0].a-shift
    if cur <= 0:
        return False
    for d, e in zip(diag[1:], off2, strict=True):
        if e.a < 0:
            raise ValueError("Negative squared off-diagonal")
        prev, cur = cur, (d.a-shift)*cur-e.b*SCALE*prev
        if cur <= 0:
            return False
    return True


def gap(diag, off2):
    """Lower bound on the smallest eigenvalue to a width of 1e-6 meV²."""
    hi = min(d.a for d in diag)
    lo = hi-2*max([SCALE]+[max(SCALE, q.b) for q in off2])
    while (hi-lo)*10**6 > SCALE:
        mid = (hi+lo)//2
        if positive(diag, off2, mid):
            lo = mid
        else:
            hi = mid
    return lo


def search(p, indices=(3, 2, 4, 1), *, iterations=90):
    best = None
    for i in indices:
        trial = estimate(p, i, iterations=iterations)
        diag, off2, measured = form(p, i, trial)
        value = gap(diag, off2)
        if best is None or value > best[0]:
            best = value, i, trial, measured
        if best[0] > 10*SCALE:
            break
    if best is None:
        raise ValueError("Empty frequency list")
    return best
