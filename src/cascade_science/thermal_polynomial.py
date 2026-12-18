"""Certified thermal triple from finitely many samples of an arbitrary causal bath.

No pole count or bound on the support of the bath is required. Frequency data
are rectangles. All interval operations use the fixed integer lattice in ipt_box.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt, prod

from .ipt_box import C, I, ONE, SCALE, ZERO, symmetric
from .ipt_exclusion import inverse, square
from .rational_bounds import pi_bounds


UNIT = 1 << 50
STEP = SCALE//UNIT
PI = I.of(*pi_bounds())


def sqrt_bound(x):
    """Nonnegative upper bound rounded outward."""
    if x.b < 0:
        raise ValueError("Negative radicand")
    return I(0, isqrt(SCALE*x.b)+1)


def product_int(a, b):
    """Exact convolution of two signed integer vectors by Kronecker substitution."""
    size = len(a)+len(b)-1
    cap = max(map(abs, a))*max(map(abs, b))*min(len(a), len(b))
    if not cap:
        return [0]*size
    width = (cap.bit_length()+8)//8
    half = 1 << (8*width-1)

    def shift(n):
        return half*((1 << (8*width*n))-1)//(2*half-1)

    def encode(vec):
        raw = b"".join((x+half).to_bytes(width, "little") for x in vec)
        return int.from_bytes(raw, "little")-shift(len(vec))

    value = encode(a)*encode(b)+shift(size)
    raw = value.to_bytes(size*width, "little")
    return [int.from_bytes(raw[j:j+width], "little")-half for j in range(0, len(raw), width)]


def _mult(a, b):
    x, y = zip(*a)
    u, v = zip(*b)
    r, s = product_int(x, u), product_int(y, v)
    z = product_int([i+j for i, j in a], [i+j for i, j in b])
    return [(p-q, t-p-q) for p, q, t in zip(r, s, z, strict=True)]


def _round(x):
    """Dyadic center and an upper bound for the radius in SCALE units."""
    y = (x.a+x.b+STEP)//(2*STEP)
    return y, max(abs(y*STEP-x.a), abs(y*STEP-x.b))


@lru_cache(maxsize=16)
def _even_weights(n, count):
    # int_0^1 exp(i*pi*(2r+1)*x) dx = 2i/(pi*(2r+1)).
    vals = [_round(2*ONE/(PI*(2*r+1))) for r in range(1-2*n, 2*n+count-1)]
    return [v for v, _ in vals], I(0, max(e for _, e in vals))


def harmonics(half, count):
    """Integrals of p(x)^2 p(1-x). p=-1/2 + sum a_j exp(-i(2j+1)pi x).

    Positive-frequency a_j are pairs of integers in units of 1/UNIT. Odd
    harmonics integrate by orthogonality, even ones by one more convolution.
    """
    n = len(half)
    if not 0 < count <= n:
        raise ValueError("Invalid number of Fourier samples")
    a = [(x, -y) for x, y in reversed(half)]+half
    b = [(-x, y) for x, y in a]
    a2 = _mult(a, a)
    ab = _mult(a, b)
    cube = _mult(a2, b)
    # Scale the even polynomial by 8 UNIT², the odd one by 8 UNIT³.
    er = [-4*x-8*u for (x, _), (u, _) in zip(a2, ab, strict=True)]
    ei = [-4*y-8*v for (_, y), (_, v) in zip(a2, ab, strict=True)]
    er[2*n-1] -= UNIT**2
    weights, error = _even_weights(n, count)
    re, im = product_int(ei, weights), product_int(er, weights)
    width = symmetric(I.of(Q(sum(map(abs, er))+sum(map(abs, ei)), 8*UNIT**2))*error)
    mul = SCALE//(8*UNIT**3)
    out = []
    for j, (x, y) in enumerate(half[:count]):
        ar, ai = cube[j+3*n-1]
        i = j+4*n-2
        rr = (8*ar+2*x*UNIT**2-re[i])*mul
        ii = (8*ai+6*y*UNIT**2+im[i])*mul
        out.append(C(I(rr, rr)+width, I(ii, ii)+width))
    return out


def frequencies(beta, delta):
    return tuple(((2*j+1)*PI/beta, d) for j, d in enumerate(delta))


def sample(beta, variance, frequencies, m, count):
    """One real chemical potential, every bath consistent with the input boxes."""
    coeff = []
    total, tail2 = ZERO, beta/4
    err2 = err1 = 0
    for w, delta in frequencies:
        g = inverse(C(m, w)-delta)
        total += g.re
        tail2 -= 2*ONE/(beta*w*w)
        x, rx = _round(g.re/beta)
        y, ry = _round((g.im+w.inv())/beta)
        err1 += 2*(rx+ry)
        err2 += 2*(rx*rx+ry*ry)
        coeff.append((x, y))
    n = len(coeff)
    t = I.of(Q(n)-Q(1, 2))
    t3 = beta*beta/(16*PI*PI*PI*t*t)
    occ = ONE/2+2*total/beta+m*tail2+symmetric((variance+square(m))*t3)
    # |G0-1/z| <= (|m|+variance/omega_N)/omega_j² by the resolvent identity.
    v = I(0, m.radius())+variance*beta/((2*n+1)*PI)
    c = beta*v/(4*PI*PI)
    sup = I(0, err1)+2*c/t
    rms = sqrt_bound(I(0, (err2+SCALE-1)//SCALE)+2*square(c)/(3*t*t*t))
    err = symmetric(beta*(3+3*sup+sup*sup)*rms)
    result = [p*beta+C(err, err) for p in harmonics(coeff, count)]
    return occ, result, (sup, rms, err)


# Use an eight-node central stencil on one cell of spacing h. The argument in
# the polynomial is (m - midpoint)/h, always in [-1/2,1/2].
STENCIL = tuple(Q(j, 2) for j in range(-7, 8, 2))


def _cardinal(u):
    coeff = [Q(1)]
    for v in STENCIL:
        if u == v:
            continue
        coeff = [(a-v*b)/(u-v) for a, b in zip([Q(0)]+coeff, coeff+[Q(0)], strict=True)]
    return tuple(I.of(t) for t in coeff)


MATRIX = tuple(zip(*(_cardinal(u) for u in STENCIL)))


def _series(values):
    return [sum(v*w for v, w in zip(values, weights, strict=True)) for weights in MATRIX]


def _eval(coeff, t):
    result = coeff[-1]
    for y in reversed(coeff[:-1]):
        result = y+t*result
    return result


class ThermalGrid:
    """Validated interpolation of n0 and the unnormalized second-order function."""

    def __init__(self, beta, variance, delta, count, denominator=8):
        if (beta.a <= 0 or variance.a < 0 or type(denominator) is not int or denominator < 1
                or type(count) is not int or not 0 < count <= len(delta)):
            raise ValueError("Invalid thermal grid parameters")
        self.points = frequencies(beta, delta)
        self.beta, self.variance = beta, variance
        self.den, self.count = denominator, count
        self.nodes, self.cells = {}, {}
        # |d^p g/dm^p|/p! <= (beta/pi)^p for real m, including p=0.
        # A product of three g has C(10,2) Leibniz terms at order eight.
        radius = I.of(prod(u*u for u in STENCIL if u > 0))
        for _ in STENCIL:
            radius *= beta/(PI*denominator)
        self.occ_err = symmetric(radius)
        self.kernel_err = symmetric(45*beta*radius)

    def at(self, j):
        if j not in self.nodes:
            m = I.of(Q(j, self.den))
            self.nodes[j] = sample(self.beta, self.variance, self.points, m, self.count)
        return self.nodes[j]

    def cell(self, j):
        if j not in self.cells:
            vals = [self.at(i) for i in range(j-3, j+5)]
            occ = _series([v for v, _, _ in vals])
            kernels = [_series(row) for row in zip(*(p for _, p, _ in vals), strict=True)]
            self.cells[j] = occ, kernels
        return self.cells[j]

    def thermal(self, j, m):
        t = m*self.den-I.of(Q(2*j+1, 2))
        if t.radius() > SCALE//2:
            raise ValueError("Extrapolation outside the interpolation cell")
        occ, coeff = self.cell(j)
        err = C(self.kernel_err, self.kernel_err)
        return _eval(occ, t)+self.occ_err, [_eval(p, t)+err for p in coeff]
