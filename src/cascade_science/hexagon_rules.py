"""Positive higher-order cubatures on the existing triangular k lattice for scalar THF."""
from fractions import Fraction as Q
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.special import roots_legendre

from .thf_reference import Lattice, hamiltonian

RULES = ("vertices", "midpoints", "edge4", "edge6", "edge8")
OUTER = ("outer4", "outer6", "outer8")
VERTICES = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))


@lru_cache
def end_corrections(order):
    """Symmetric end corrections to the one-dimensional trapezoidal rule."""
    if order not in (4, 6, 8):
        raise ValueError("Only orders 4, 6 and 8 are supported")
    rhs = (0, Q(1, 12), 0, Q(-1, 120), 0, Q(1, 252), 0)
    n = order-1
    a = [[Q(j**k) for j in range(n)]+[Q(rhs[k])] for k in range(n)]
    for i in range(n):
        pivot = a[i][i]
        a[i] = [v/pivot for v in a[i]]
        for j in range(n):
            if j != i:
                a[j] = [x-a[j][i]*y for x, y in zip(a[j], a[i], strict=True)]
    return tuple(row[-1] for row in a)


def line(length, order):
    """Return exact weights on j/length including both endpoints."""
    if type(length) is not int or length < order-2:
        raise ValueError("Too few intervals for this endpoint stencil")
    weights = [Q(1)]*(length+1)
    weights[0] = weights[-1] = Q(1, 2)
    for j, c in enumerate(end_corrections(order)):
        weights[j] += c
        weights[length-j] += c
    if min(weights) <= 0 or sum(weights) != length:
        raise ValueError("Rule fails positivity or mass preservation")
    return tuple(w/length for w in weights)


def points(model, i, j, length):
    radius = 2*1.703*np.sin(np.deg2rad(model.theta)/2)
    return (1j*i+(-np.sqrt(3)+1j)*j/2)*(radius/length)


def _boundary_weights(i, j, length, order):
    """Faces and adjacent pairs only, even where nonadjacent stencils overlap."""
    if length < order-2:
        raise ValueError("Face stencil extends beyond the central row")
    delta = np.zeros(2*length+1)
    delta[:order-1] = end_corrections(order)
    delta[0] -= .5
    w = np.ones(i.shape)
    previous = delta[length+j]
    for normal in (i, i+j, j, -i, -i-j, -j):
        current = delta[length-normal]
        w += current*(1+previous)
        previous = current
    if not np.all(w > 0):
        raise ArithmeticError("Quadrature no longer positive")
    return w/(3*length**2)


def axial(length, rules=RULES):
    if (type(length) is not int or not 1 <= length <= 2048 or not rules
            or len(set(rules)) != len(rules) or not set(rules) <= set(RULES+OUTER)):
        raise ValueError("Invalid lattice or rules")
    if "midpoints" in rules and length % 2:
        raise ValueError("Midpoint rule needs an even lattice length")
    span = np.arange(-length, length+1)
    a, b = np.meshgrid(span, span)
    valid = abs(a+b) <= length
    i, j = a[valid], b[valid]
    vertices = 1/((1+(abs(i) == length)+(abs(j) == length)+(abs(i+j) == length))*(3*length**2))
    columns = []
    for rule in rules:
        if rule == "vertices":
            columns.append(vertices)
        elif rule == "midpoints":
            columns.append(np.where((i % 2 == 0) & (j % 2 == 0), 0., (4/3)*vertices))
        elif rule in OUTER:
            columns.append(_boundary_weights(i, j, length, int(rule[-1])))
        else:
            weights = np.asarray(line(length, int(rule[-1])), dtype=float)
            x, y = np.meshgrid(np.arange(length+1), np.arange(length+1))
            root = np.outer(weights, weights)/6
            result = np.zeros_like(a, float)
            for k, (u, v) in enumerate(VERTICES):
                s, t = VERTICES[(k+2) % 6]
                result[v*x+t*y+length, u*x+s*y+length] += root
            columns.append(result[valid])
    w = np.stack(columns, axis=1)
    if np.min(w) < 0 or abs(w.sum(axis=0)-1).max() > 2.e-10:
        raise ArithmeticError("Unexpected mass or sign")
    return i, j, w


def lattice(model, length, rule):
    i, j, w = axial(length, (rule,))
    take = w[:, 0] > 0
    return Lattice(hamiltonian(model, points(model, i[take], j[take], length)), w[take, 0])


@lru_cache(maxsize=8)
def orbits(length, rules):
    """Use exact integral orbit invariants before evaluating the Hamiltonian."""
    i, j, weights = axial(length, rules)
    invariants = np.column_stack((i*i+i*j+j*j, i*j*(i+j)))
    classes, inv = np.unique(invariants, axis=0, return_inverse=True)
    weights = np.stack([np.bincount(inv, w) for w in weights.T], axis=1)
    return classes[:, 0]/length**2, (3*np.sqrt(3)/2)*classes[:, 1]/length**3, weights


def constants(model):
    radius = 2*1.703*np.sin(np.deg2rad(model.theta)/2)
    return (model.velocity*radius)**2, model.prime*radius, (model.lam*4*np.pi/3)**2


def coefficients(model, r2, harmonic):
    velocity, p, alpha = constants(model)
    g = model.gamma
    t = np.exp(-alpha*r2)
    a = t*(g*g+p*p*r2)
    d = velocity*r2
    s = (t*(g*g-p*p*r2))**2
    b = -4*model.m*velocity*g*p*t*harmonic
    return np.ascontiguousarray(np.column_stack((a, d, s, b)))


@njit(cache=True, error_model="numpy")
def _eval(flist, clist, params, weights, m2):
    """Resolve the two separate traces using the determinant identity and Kahan sums."""
    n = weights.shape[1]
    out = np.zeros((len(flist), n, 2), np.complex128)
    err = np.zeros((n, 2), np.complex128)
    for j in range(len(flist)):
        f, c = flist[j], clist[j]
        c2, f2 = c*c, f*f
        e = c2-m2
        err[:] = 0.
        for i in range(len(params)):
            a, d, s, b = params[i]
            h = (c2-d)*(c2-d)-m2*c2
            inv = 1/(f2*h+2*a*f*c*(d-e)+s*e+b*f)
            gf = (f*h+a*c*(d-e)+.5*b)*inv
            gc = (f2*c*(c2-d-.5*m2)+.5*a*f*(d-e-2*c2)+.5*s*c)*inv
            for k in range(n):
                for t in range(2):
                    term = (gc if t else gf)*weights[i, k]-err[k, t]
                    val = out[j, k, t]+term
                    err[k, t] = (val-out[j, k, t])-term
                    out[j, k, t] = val
    return out


def sums(model, length, f, c, rules=RULES):
    r2, harmonic, weights = orbits(length, tuple(rules))
    f, c = np.asarray(f, complex), np.asarray(c, complex)
    if f.ndim != 1 or c.shape != f.shape or not len(f) or np.min([f.imag, c.imag]) <= 0:
        raise ValueError("Expected upper half-plane inputs")
    result = _eval(f, c, coefficients(model, r2, harmonic), weights, model.m**2)
    if not np.isfinite(result).all():
        raise ArithmeticError("Unresolved denominator")
    return result


def boundary(model, f, c, order=48):
    """Coefficient of L^{-2} by Gauss quadrature of the outward normal derivative."""
    y, weights = roots_legendre(order)
    x = np.sqrt(3)/2
    y = y*.5
    r2, harmonic = x*x+y*y, x*(x*x-3*y*y)
    velocity, p, alpha = constants(model)
    g, m2 = model.gamma, model.m**2
    f, c = np.asarray(f, complex)[:, None], np.asarray(c, complex)[:, None]
    envelope = np.exp(-alpha*r2)
    dd = 2*x*velocity
    da = 2*x*envelope*(p*p-alpha*(g*g+p*p*r2))
    ds = -4*x*envelope**2*(g*g-p*p*r2)*(p*p+alpha*(g*g-p*p*r2))
    c2, f2 = c*c, f*f
    e = c2-m2
    total = np.zeros((len(f), 2), complex)
    for sign in (-1, 1):
        a, d, s, b = coefficients(model, r2, sign*harmonic).T
        db = -4*model.m*velocity*g*p*envelope*sign*(3*(x*x-y*y)-2*x*alpha*harmonic)
        h = (c2-d)**2-m2*c2
        dh = -2*(c2-d)*dd
        z = f2*h+2*a*f*c*(d-e)+s*e+f*b
        dz = f2*dh+2*f*c*(da*(d-e)+a*dd)+ds*e+f*db
        num_f = f*h+a*c*(d-e)+.5*b
        df = f*dh+c*(da*(d-e)+a*dd)+.5*db
        num_c = f2*c*(c2-d-.5*m2)+.5*a*f*(d-e-2*c2)+.5*s*c
        dc = -f2*c*dd+.5*f*(da*(d-e-2*c2)+a*dd)+.5*ds*c
        for j, (num, der) in enumerate(((num_f, df), (num_c, dc))):
            total[:, j] += ((der-num*dz/z)/z)@weights
    # Three edges of each type. The normalized hexagon has area 3 sqrt(3)/2.
    return total*(3*.5/(16*3*x))
