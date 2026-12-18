"""Finite axial THF mesh with exact multiplicities for the paired determinant."""
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache

from .hexagon_bounds import (GAMMA, MASS, PRIME, TWO_ALPHA, V, _exp_negative, check_constants,
                             variance)
from .ipt_box import C, I, SCALE, ZERO
from .ipt_exclusion import square
from .lattice_jets import kernel


@lru_cache(maxsize=5)
def orbits(size):
    """Group k and -k using rational |k|² and Re(k³)² in units of the zone radius."""
    if type(size) is not int or not 1 <= size <= 48:
        raise ValueError("Invalid mesh length")
    weights = defaultdict(Q)
    for i in range(-size, size+1):
        for j in range(-size, size+1):
            faces = abs(i), abs(j), abs(i+j)
            if max(faces) > size:
                continue
            x2, y2 = Q(3*j*j, 4*size**2), Q((2*i+j)**2, 4*size**2)
            key = x2+y2, x2*(x2-3*y2)**2
            weights[key] += Q(1, (1+faces.count(size))*3*size**2)
    if sum(weights.values()) != 1:
        raise ArithmeticError("Mesh does not have unit mass")
    return tuple((r, t, w) for (r, t), w in sorted(weights.items()))


@lru_cache(maxsize=5)
def grid_rows(size):
    check_constants()
    rows = []
    for r, t, weight in orbits(size):
        r2 = I.of(r)
        g = _exp_negative(-TWO_ALPHA*r2)
        a = g*(square(GAMMA)+square(PRIME)*r2)
        b = square(g*(square(GAMMA)-square(PRIME)*r2))
        d = square(V)*r2
        ang = square(4*MASS*square(V)*GAMMA*PRIME*g)*I.of(t)
        rows.append((I.of(weight), a, b, d, ang))
    return tuple(rows)


def invariants(size):
    if size == 0:
        return variance(), I.of(Q(5, 12))
    rows = grid_rows(size)
    mass = sum(w*a for w, a, _, _, _ in rows)
    second = sum(r*w for r, t, w in orbits(size))
    if mass.a <= 0 or mass.b > 729*SCALE:
        raise ArithmeticError("Mass outside the proof hypothesis")
    return mass, I.of(second)


def integrate_mesh(f, c, size):
    """Both normalized traces and their three independent partial derivatives."""
    acc = [C(ZERO)]*5
    for w, a, b, d, ang in grid_rows(size):
        acc = [x+y*w for x, y in zip(acc, kernel(f, c, a, b, d, ang), strict=True)]
    return acc
