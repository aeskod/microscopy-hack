"""Integer enclosures of the continuous THF lattice for one specified material.

Cartesian triangle quadrature, including the error of the integral, rather
than the radial rule used to find the candidate. Legendre seeds are numerical.
Every node, weight and accept/reject comparison is subsequently certified.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import ceil, factorial, log

from scipy.special import roots_legendre

from .ipt_box import C, I, SCALE, ONE, ZERO, symmetric
from .ipt_exclusion import inverse, square

def _atan(d):
    val = sum(Q((-1)**j, (2*j+1)*d**(2*j+1)) for j in range(48))
    return I.of(val, val+Q(1, 97*d**97))


PI = 16*_atan(5)-4*_atan(239)


def _guess(n, x):
    # Newton iteration is only a proposal. The bracket is checked independently.
    bits = 152
    unit = 1 << bits
    a = round(float(x)*unit)
    for _ in range(3):
        p, q = unit, a
        for j in range(2, n+1):
            p, q = q, (((2*j-1)*a*q >> bits)-(j-1)*p)//j
        a -= (unit**2-a*a)*q//(n*(unit*p-a*q))
    return a >> (bits-96)


def _legendre(n, a):
    # Return n! 2^(96 n) P_n(a/2^96), and the preceding such integer.
    p, q = 1, a
    for j in range(2, n+1):
        p, q = q, (2*j-1)*a*q-((j-1)**2*p << 192)
    return q, p


@lru_cache(maxsize=36)
def legendre(n):
    """Enclose n positive quadrature weights for uniform probability on [0,1]."""
    if type(n) is not int or not 1 <= n <= 4096:
        raise ValueError("Invalid quadrature order")
    unit, end = 1 << 96, -(1 << 96)
    den = factorial(n-1) << (96*(n-1))
    result = []
    for x0 in roots_legendre(n)[0]:
        a = _guess(n, x0)
        l, r = a-2, a+2
        sign, val = _legendre(n, l)
        alt, _ = _legendre(n, r)
        if not (end < l < r < unit and ((sign < 0 < alt) or (alt < 0 < sign))):
            raise ArithmeticError("Missing Legendre root")
        end = r
        node = I.of(Q(l, unit), Q(r, unit))
        # |P_(n-1)| <= 1. Markov's inequality bounds its derivative by (n-1)^2.
        div = I.of(Q(val, den))+symmetric(I.of(Q((n-1)**2*(r-l), unit)))
        weight = (1-square(node))/square(n*div)
        if weight.a <= 0:
            raise ArithmeticError("Unresolved Gauss weight")
        result.append(((1+node)/2, weight))
    s = sum(w for x, w in result)
    if not s.a <= SCALE <= s.b:
        raise ArithmeticError("Invalid mass of quadrature rule")
    return tuple(result)


def _radius():
    # Small-angle sine, alternating enclosure after the term of degree 15.
    t = PI*I.of("1.06")/360
    y = t
    val = t
    for j in range(1, 9):
        y = -y*t*t/((2*j)*(2*j+1))
        if j < 8:
            val += y
    return I.of("3.406")*(val+symmetric(y))


RADIUS = _radius()
TWO_ALPHA = square(I.of(".339")*4*PI/3)
MASS = I.of("2.528")
GAMMA = I.of("-26.184")
PRIME = 1633*RADIUS
V = -4335*RADIUS


def check_constants():
    # The analytic strip proof is specialized to these dimensionless bounds.
    if not (2*SCALE <= TWO_ALPHA.a <= TWO_ALPHA.b <= 21*SCALE//10
            and V.radius() <= 138*SCALE and PRIME.radius() <= 52*SCALE
            and GAMMA.radius() <= 27*SCALE):
        raise ArithmeticError("Material exceeds strip bounds")


def _exp_negative(t):
    """exp(t), -2.1 <= t <= 0. Evaluate at t/8 and square three times."""
    if t.a < -21*SCALE//10 or t.b > 0:
        raise ArithmeticError("Gaussian outside the analytic range")
    x = t/8
    s = ONE
    for j in range(19, 0, -1):
        s = ONE+x*s/j
    # |x| < 1/3, omitted term at most (1/3)^20 / 20!.
    s += I.of(0, Q(1, 3**20*factorial(20)))
    for _ in range(3):
        s = square(s)
    return s


def nodes(ns, nt):
    """Fold the hexagon by reflection and threefold symmetry and pair k,-k."""
    check_constants()
    v2, p2 = square(V), square(PRIME)
    coeff = square(4*MASS*v2*GAMMA*PRIME)
    for x, wx in legendre(ns):
        x2 = square(x)
        kx = 3*x2/4
        for y, wy in legendre(nt):
            ky = x2*square(y)/4
            r2 = kx+ky
            g = _exp_negative(-TWO_ALPHA*r2)
            a = g*(square(GAMMA)+p2*r2)
            b = square(g*(square(GAMMA)-p2*r2))
            d = v2*r2
            ang = coeff*square(g)*kx*square(kx-3*ky)
            yield 2*x*wx*wy, a, b, d, ang


def error_bound(rho, bound, order):
    """A positive Gauss rule integrates degree 2n-1 exactly."""
    return 4*bound/((rho-1)*rho**(2*order-1))


def variance():
    """Enclose the mass of the hybridization measure in meV squared."""
    order = 32
    approx = sum(w*a for w, a, _, _, _ in nodes(order, order))
    err = 2*error_bound(Q(3, 2), 10**5, order)
    return approx+symmetric(I.of(err))


def plan(f, c):
    """Choose certified orders for two Cartesian integrations independently."""
    y = min(f.im.a, c.im.a)//SCALE
    if y < 1:
        raise ValueError("Inadequate damping for this certificate")
    target = Q(1, 10**11)*Q(60**2, 60**2+y**2)
    degrees, errors = [], []
    for scale in (2, 4):
        # Imaginary displacement in k/R at most (rho-1)/scale.
        rho = 1+scale*min(Q(2, 5), Q(7*y, 8*300))
        bound = Q(24, y)
        n = max(1, ceil(.5*(1+log(float(8*bound/((rho-1)*target)))/log(float(rho)))))
        while error_bound(rho, bound, n) > target/2:
            n += 1
        degrees.append(n)
        errors.append(error_bound(rho, bound, n))
    return tuple(degrees), I.of(sum(errors))


def integrate(inputs, orders):
    """Enclose each averaged f resolvent. Inputs sharing one rule reuse the nodes."""
    pairs = []
    mass2 = square(MASS)
    for f, c in inputs:
        dims, err = plan(f, c)
        if any(a < b for a, b in zip(orders, dims, strict=True)):
            raise ArithmeticError("Insufficient integration order")
        pairs.append((inverse(2*f), f*f, c*c, 2*f*c, c*c-mass2, symmetric(err)))
    acc = [C(ZERO)]*len(pairs)
    for w, a, b, d, ang in nodes(*orders):
        for j, (norm, f2, c2, fc, e, _) in enumerate(pairs):
            h = f2*((c2-d)*(c2-d)-mass2*c2)
            k = b*e
            l = h+fc*a*(d-e)+k
            den = l*l-f2*ang
            # Avoid losing a reciprocal to underflow on the fixed integer grid.
            bits = max(den.re.radius(), den.im.radius()).bit_length()-SCALE.bit_length()
            if bits >= SCALE.bit_length():
                raise ArithmeticError("Unresolvable scale")
            unit = SCALE >> max(0, bits)
            scale = I(unit, unit)
            val = ((h-k)*l*scale)*inverse(den*scale)
            acc[j] += w*val
    # Integral of the constant term is exactly one.
    return [norm*(1+v)+C(err, err) for v, (norm, *_, err) in zip(acc, pairs, strict=True)]
