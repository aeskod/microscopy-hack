"""Thermal value and first variation of the unnormalized IPT numerator.

Uniform error bounds at a positive rational reference bath. The differential
acts on the two real components of arbitrary low Matsubara perturbations.
"""
from fractions import Fraction as Q

from .hexagon_bounds import PI
from .ipt_box import C, I, ONE, SCALE, ZERO, symmetric
from .ipt_exclusion import inverse, square
from .thermal_polynomial import UNIT, _mult, _round, harmonics, product_int, sqrt_bound


def conj(z):
    return C(z.re, -z.im)


def shrink(z):
    r, a = _round(z.re)
    i, b = _round(z.im)
    return (r, i), a+b


def even_kernel(half, count):
    """Fourier coefficients at integer modes of 2p(x)p(1-x) and p(x)^2."""
    n = len(half)
    if not 1 <= count <= 2*n-1:
        raise ValueError("Invalid frequency range")
    a = [(x, -y) for x, y in reversed(half)]+half
    b = [(-x, y) for x, y in a]
    a2 = _mult(a, a)
    ab = _mult(a, b)
    # Index r=h-k, min r=-(n-1), max r=count+n.
    weights = [_round((2*ONE)/(PI*(2*r-1))) for r in range(1-n, count+n+1)]
    w, errors = zip(*weights)
    bound = I(0, max(errors))*I.of(Q(sum(abs(x)+abs(y) for x, y in a), UNIT))
    err = symmetric(bound)
    re, im = product_int([y for _, y in a], w), product_int([x for x, _ in a], w)
    v = SCALE//(UNIT*UNIT)
    first, second = [], []
    for h in range(count+1):
        j = h+2*n-1
        x, y = a2[j]
        p, q = ab[j]
        # A+B has purely imaginary odd coefficients. Multiplication by
        # the imaginary integration kernel makes their contribution real.
        r0 = (2*p+2*re[j])*v+(SCALE//2 if not h else 0)
        i0 = 2*q*v
        r1 = (x+re[j])*v+(SCALE//4 if not h else 0)
        i1 = (y-im[j])*v
        first.append(C(I(r0, r0)+2*err, I(i0, i0)))
        second.append(C(I(r1, r1)+err, I(i1, i1)+err))
    return first, second


def _hermitian(values):
    return [conj(v) for v in values[:0:-1]]+values


def derivative_m(g, first, second, count):
    """Apply the two discrete convolution operators to -G0² on the whole grid."""
    n = len(g)
    if len(first) != count+n or len(second) != count+n:
        raise ValueError("Missing response coefficient")
    deriv, error = zip(*(shrink(-a*a) for a in _hermitian_odd(g)))
    a, ea = zip(*(shrink(p) for p in _hermitian(first)))
    b, eb = zip(*(shrink(p) for p in _hermitian(second)))
    # Absolute bounds for both the rounding of the convolution and its factors.
    s = I.of(Q(sum(abs(r)+abs(i) for r, i in deriv), UNIT))
    t = I.of(Q(max(abs(r)+abs(i) for r, i in a+b), UNIT))
    e1, e2 = I(0, sum(error)), I(0, max(ea)+max(eb))
    err = symmetric(e2*s+(2*t+e2)*e1)
    part1 = _mult(list(deriv), list(a))
    part2 = _mult(list(reversed(deriv)), list(b))
    vals = []
    v = SCALE//(UNIT*UNIT)
    for j in range(count):
        pos = j+n+len(first)-1
        k, l = part1[pos]
        r, i = part2[pos]
        rr, ii = v*(k-r), v*(l-i)
        vals.append(C(I(rr, rr)+err, I(ii, ii)+err))
    return vals


def _hermitian_odd(values):
    return [conj(v) for v in reversed(values)]+values


def center(beta, m, delta, count, low, cap=729):
    """Return intervals for K*, dK/dm, and the convolution weights for dK/dDelta."""
    n = len(delta)
    if not 1 <= low <= count < n or n < 2:
        raise ValueError("Need more thermal than lattice frequencies")
    coeff, g, err1, err2 = [], [], 0, 0
    for j, d in enumerate(delta):
        w = (2*j+1)*PI/beta
        y = inverse(C(m, w)-d)
        g.append(y)
        x, rx = _round(y.re/beta)
        t, rt = _round((y.im+w.inv())/beta)
        coeff.append((x, t))
        err1 += 2*(rx+rt)
        err2 += 2*(rx*rx+rt*rt)
    v = I(0, m.radius())+cap*beta/((2*n+1)*PI)
    u = beta*v/(4*PI*PI)
    t = I.of(Q(n)-Q(1, 2))
    sup = I(0, err1)+2*u/t
    rms = sqrt_bound(I(0, (err2+SCALE-1)//SCALE)+2*square(u)/(3*t*t*t))
    # For g=-int exp(-beta E x)/(1+exp(-beta E)), |g|<=1 and TV(g)<=2.
    # Either product g(x)^2 or g(x)g(1-x) has TV<=4. At nonzero integer h,
    # its Fourier coefficient is <=(4+1)/(2 pi |h|) <= 1/|h|.
    linear = 3*(I(0, err1)+2*u/t/(n-count))
    err = symmetric(beta*(linear+(3+sup)*square(rms)))
    values = [z*beta+C(err, err) for z in harmonics(coeff, count)]
    # Increase each test-function enclosure before the derivative convolution.
    a, b = even_kernel(coeff, n+count-1)
    width = symmetric((2+sup)*rms)
    a = [z+C(2*width, 2*width) for z in a]
    b = [z+C(width, width) for z in b]
    dm = derivative_m(g, a, b, count)
    omitted = symmetric(3*square(beta)/(2*PI*PI*t*(n-count)))
    dm = [z+C(omitted, omitted) for z in dm]
    return dict(value=values, dm=dm, a=a[:count+low], b=b[:count+low], weiss=g,
                diagnostics=dict(sup=sup, rms=rms, thermal=err, derivative_tail=omitted))
