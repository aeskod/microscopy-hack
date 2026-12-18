"""Positive discrete bath proposals. Exact error certificates live in thermal_distance."""
from fractions import Fraction as Q

import numpy as np
from scipy.special import roots_legendre

from .thermal_distance import measure


def arrays(raw):
    bath = measure(raw)
    if not bath:
        raise ValueError("A proposal needs a nonempty measure")
    x, w = np.array(bath, dtype=float).T
    if min(w) <= 0 or not np.isfinite([x, w]).all():
        raise ValueError("Cannot represent the discrete measure in double precision")
    return x, w


def delta(input_bath, z):
    if not input_bath:
        return np.zeros_like(z, complex)
    x, w = arrays(input_bath)
    return (1/(np.asarray(z, complex)[..., None]-x))@w


def quantize(x, w, mass=None):
    """Record poles as rationals. Match the zeroth moment exactly if requested."""
    if (len(x) != len(w) or min(w) < 0 or not np.isfinite([x, w]).all()
            or mass is not None and mass <= 0):
        raise ArithmeticError("Invalid positive quadrature")
    out = [(Q(str(float(t))), Q(str(float(a)))) for t, a in zip(x, w, strict=True) if a > 0]
    if mass is not None:
        index = max(range(len(out)), key=lambda i: out[i][1])
        t, a = out[index]
        out[index] = t, a+mass-sum(b for e, b in out)
    return measure(out)


def diagonal(x, w, basis):
    """Compression of multiplication by real x onto the span of basis columns."""
    q, _ = np.linalg.qr(basis, mode="reduced")
    h = q.T@(x[:, None]*q)
    e, v = np.linalg.eigh((h+h.T)*.5)
    return e, (v.T@(q.T@np.sqrt(w)))**2


def rational(input_bath, scales, mass=False):
    """Project on real and imaginary parts of rational functions with prescribed poles."""
    source = measure(input_bath)
    x, w = arrays(source)
    a = np.asarray(scales, float)
    if a.ndim != 1 or not np.isfinite(a).all() or np.any(a <= 0) or (not len(a) and not mass):
        raise ValueError("Require positive scales or the constant vector")
    if 2*len(a)+int(mass) >= len(x):
        return source
    v = np.sqrt(w)
    columns = [v] if mass else []
    phase = np.ones_like(x, dtype=complex)
    for level in a:
        u = v*phase/(x-1j*level)
        columns.extend((u.real, u.imag))
        phase *= (x+1j*level)/(x-1j*level)
    y, b = diagonal(x, w, np.column_stack(columns))
    return quantize(y, b, sum(b for e, b in source) if mass else None)


def greedy(input_bath, beta, steps, power=.25, mass=True):
    """Successive rational rules, adding the largest weighted imaginary-axis residual."""
    beta = float(beta)
    if (not np.isfinite([beta, power]).all() or beta <= 0 or not 0 <= power < 1
            or type(steps) is not int or steps < 1):
        raise ValueError("Require positive beta, steps and a power in [0,1)")
    x, _ = arrays(input_bath)
    first = np.pi/beta
    scales = np.r_[1:32:2, np.geomspace(33., max(64., 4*max(abs(x))/first), 256)]*first
    target = delta(input_bath, 1j*scales)
    used, picks = [], []
    for j in range(steps):
        if j == 0:
            k = 0
        else:
            residual = scales**power*abs(target-delta(rule, 1j*scales))
            residual[used] = -1
            k = int(np.argmax(residual))
        used.append(k)
        picks.append(scales[k])
        rule = rational(input_bath, picks, mass)
        yield tuple(picks), rule
        if len(rule) >= len(x):
            break


def geometric(input_bath, beta, order, clip=None):
    """Positive Gaussian rules on dyadic cells in |beta*x|, optionally clipping tails."""
    beta = Q(beta)
    if beta <= 0 or type(order) is not int or order < 1 or (
            clip is not None and (type(clip) is not int or not 0 <= clip < 128)):
        raise ValueError("Invalid dyadic rule")
    cells = {}
    for x, w in measure(input_bath):
        if clip is not None:
            width = Q(2**clip)/beta
            x = min(width, max(x, -width))
        s = beta*abs(x)
        j = 0
        while s >= 1:
            s /= 2
            j += 1
        key = j if x >= 0 else -j-1
        cells.setdefault(key, []).append((x, w))
    out = []
    for entries in cells.values():
        entries = measure(entries)
        if len(entries) <= order:
            out.extend(entries)
            continue
        x, w = arrays(entries)
        t = (2*x-x.max()-x.min())/(x.max()-x.min())
        basis = np.sqrt(w[:, None])*np.polynomial.chebyshev.chebvander(t, order-1)
        y, a = diagonal(x, w, basis)
        out.extend(quantize(y, a, sum(w for x, w in entries)))
    return measure(out)


def thermal_grid(beta, band, degree):
    """Diagnostic integration only, with dyadic refinement around both time boundaries."""
    length = max(1, int(np.ceil(np.log2(max(1., beta*band)))))
    left = np.r_[0., np.exp2(np.arange(-length, 0))]
    grid = np.r_[left, 1-left[-2::-1]]
    x, w = roots_legendre(degree)
    t = grid[:-1, None]+np.diff(grid)[:, None]*(x+1)/2
    weight = np.diff(grid)[:, None]*w/2
    return beta*t.ravel(), beta*weight.ravel()


def estimate(beta, first, second, degree=24):
    """Direct numerical time integral of the absolute residual, not an enclosure."""
    beta = float(beta)
    x, w = arrays(first)
    y, a = arrays(second)
    levels = np.r_[x, y]
    t, p = thermal_grid(beta, max(abs(levels)), degree)
    dt = np.where(levels >= 0, t[:, None], beta-t[:, None])
    c = np.r_[w, -a]/(1+np.exp(-beta*abs(levels)))
    return float(p@abs(np.exp(-dt*abs(levels))@c))


def matrix_rule(levels, coupling, scales, relative=1.e-12):
    """Finite matrix illustration of the rank issue, not an interval certificate.

    Coupling is a complex matrix of shape (bath orbitals, impurity modes).
    The returned rows refer to the compressed eigenbasis.
    """
    x = np.asarray(levels, float)
    w = np.asarray(coupling, complex)
    a = np.asarray(scales, float)
    if (x.ndim != 1 or w.ndim != 2 or len(w) != len(x) or not w.size or not 0 < relative < 1
            or a.ndim != 1 or not len(a) or np.any(a <= 0) or not np.isfinite(x).all()
            or not np.isfinite(w).all() or not np.isfinite(a).all()):
        raise ValueError("Invalid finite bath or projection parameters")
    vectors = []
    phase = np.ones_like(x, dtype=complex)
    for y in a:
        u = phase/(x-1j*y)
        vectors.extend((u[:, None]*w, u.conj()[:, None]*w))
        phase *= (x+1j*y)/(x-1j*y)
    q, s, _ = np.linalg.svd(np.column_stack(vectors), full_matrices=False)
    q = q[:, s > relative*s[0]]
    h = q.conj().T@(x[:, None]*q)
    e, v = np.linalg.eigh((h+h.conj().T)*.5)
    return e, v.conj().T@(q.conj().T@w)
