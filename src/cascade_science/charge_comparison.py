"""Thermal shape exclusions for independent cells with arbitrary internal spectra.

The proof uses convex order on the integer charge axis. The Gaussian and
two-charge tilts are computed independently at each temperature. Floating
point only proposes roots. Signs and the outer bounds use integer intervals.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import exp, log

from .ipt_box import I, ONE, SCALE, exp_interval

KB = Q(".08617333262")


def _terms(v, a, minus, plus):
    """r^k a^(k(k-1)/2), k=-minus..plus, using two multiplicative recurrences."""
    up = down = ONE
    r = exp_interval(v)
    rise, fall = r, a/r
    yield 0, ONE
    for k in range(1, plus+1):
        up, rise = up*rise, rise*a
        yield k, up
    for k in range(1, minus+1):
        down, fall = down*fall, fall*a
        yield -k, down


def _zero(x, minus, plus, ratio):
    if not (isinstance(x, Q) and 0 < x < 1 and isinstance(ratio, Q) and 0 <= ratio <= 256
            and type(minus) is int and type(plus) is int and 0 <= minus <= 32 and 1 <= plus <= 32):
        raise ValueError("Expected rational interior filling, curvature and valid integer support")
    # Solve for v=log(p_1/p_0), the dimensionless tilt about one charging step.
    xx = float(x)
    if (minus, plus) == (0, 1):
        center = log(xx/(1-xx))
    else:
        c = [(k, float(ratio)*k*(k-1)/2) for k in range(-minus, plus+1)]
        low, high = -60., 60.
        for _ in range(58):
            mid = .5*(low+high)
            largest = max(k*mid-e for k, e in c)
            if sum((k-xx)*exp(k*mid-e-largest) for k, e in c) < 0:
                low = mid
            else:
                high = mid
        center = .5*(low+high)
    a = exp_interval(I.of(-ratio))

    def sign(v):
        return sum((k*x.denominator-x.numerator)*w
                   for k, w in _terms(I.of(v), a, minus, plus))

    r = Q(center)
    for exponent in (44, 38, 32, 26):
        lo, hi = r-Q(1, 2**exponent), r+Q(1, 2**exponent)
        if sign(lo).b < 0 < sign(hi).a:
            return I.of(lo, hi)
    raise ArithmeticError("Could not certify the tilt")


@lru_cache(maxsize=65536)
def gaussian(x, minus, plus, ratio):
    return _zero(x, minus, plus, ratio)


@lru_cache(maxsize=512)
def log_odds(x):
    return _zero(x, 0, 1, Q(0))


def span(x, y, t, gap, minus=4, plus=4):
    """Bounds on mu(y)-mu(x) for one step and F''_discrete >= gap."""
    if not (isinstance(t, Q) and t > 0 and isinstance(gap, Q) and gap >= 0 and 0 < x < y < 1):
        raise ValueError("Use two ordered interior points and rational t>0, gap>=0")
    tight = gaussian(y, minus, plus, gap/t)-gaussian(x, minus, plus, gap/t)
    dilute = log_odds(y)-log_odds(x)
    return I.of(t)*I(tight.a, dilute.b)


def contrast(points, weights, t0, t1, gap, j=0):
    """Bound sum_i w_i [mu(j+x_i, t1)-mu(j+x_i, t0)] for sum w=0."""
    if (not isinstance(t0, Q) or not isinstance(t1, Q) or not 0 < t0 < t1 or
            not -4 <= j < 4 or type(j) is not int or len(points) != len(weights) or
            len(points) < 2 or any(type(w) is not int for w in weights) or sum(weights) != 0):
        raise ValueError("Invalid temperatures, interval or contrast")
    result = I.of(0)
    for i, (x, y) in enumerate(zip(points[:-1], points[1:], strict=True)):
        change = span(x, y, t1, gap, j+4, 4-j)-span(x, y, t0, gap, j+4, 4-j)
        result += sum(weights[i+1:])*change
    return result


def _ln1p(value):
    """Upper and lower bounds on log(1+v) for 0 <= v <= 1/4."""
    if value.a < 0 or 4*value.b > SCALE:
        raise ValueError("Logarithm outside the small-tail range")
    if value.a != value.b:
        return I(_ln1p(I(value.a, value.a)).a, _ln1p(I(value.b, value.b)).b)
    # Two consecutive partial sums of the alternating series.
    power = value
    s = I.of(0)
    for k in range(1, 31):
        s += (-1)**(1+k)*(power/k)
        power *= value
    return I(s.a, (s+power/31).b)


def _exchange(t, u):
    """Bounds on h_j=(F_j^can-F_j^ex)/t, j=0,1,2,3, uniform in splitting."""
    a = exp_interval(I.of(-u/(2*t)))
    far = a*a
    far *= far
    # Two sides of a Gaussian, k>=2. The first omitted term is a^4.
    # Its successors have ratio a^(2k+1) <= a^5.
    rest = 2*far/(1-far*a)
    # Rational outer bounds on sqrt(g_{j-1}g_{j+1})/g_j from Newton's inequalities.
    top = [Q(4, 5), Q(791, 1000), Q(756, 1000), Q(662, 1000)]
    # For j=1,2 we can use the respective values at infinite splitting as lower
    # bounds. For j=3 the same lower bound holds as for j=1, but isn't needed.
    bottom = [Q(0), Q(612, 1000), Q(2, 3), Q(612, 1000)]
    hs = []
    for b, c in zip(bottom, top, strict=True):
        lo = _ln1p(2*I.of(b)*a)
        hi = _ln1p(2*I.of(c)*a+rest)
        hs.append(I(max(0, lo.a), hi.b))
    return 3*hs[1]-3*hs[2]+hs[3]-hs[0]


def quartet_ceiling(t0, t1, u):
    """Ceiling on D0-2D1+D2, D_j=Sbar(j+1)-Sbar(j), any fixed splitting."""
    if not (all(isinstance(x, Q) for x in (t0, t1, u)) and 0 < t0 < t1 and u > 0):
        raise ValueError("Use rational energies 0 < t0 < t1 and U > 0")
    canonical = _ln1p(I.of(Q(5, 27)))
    correction = (I.of(t1)*_exchange(t1, u)-I.of(t0)*_exchange(t0, u))/I.of(t1-t0)
    return canonical, canonical+correction


def _ratios(h):
    """Lower/upper ratios of adjacent canonical degeneracies at h=sqrt(r)/(1+r)."""
    from math import isqrt

    def root(v):
        if v.a < 0:
            raise ValueError("Nonpositive radicand")
        return I(isqrt(v.a*SCALE), isqrt(v.b*SCALE)+1)

    w = h*h
    p0, p1, p2, p3, p4 = 1+12*w+6*w*w, 4+12*w, 6+4*w, I.of(4), ONE
    return (h*p1/p0, root(p0*p2)/p1, root(p1*p3)/p2, root(p2*p4)/p3)


def split_ceiling(t0, t1, u, parts=128):
    """Tighter ceiling by enclosing the four adjacent ratios with a common splitting."""
    _, coarse = quartet_ceiling(t0, t1, u)
    if type(parts) is not int or not 32 <= parts <= 16384:
        raise ValueError("Require 32 to 16384 cells in the positive half interval")
    a = exp_interval(I.of(-u/(2*t1)))
    f = a*a
    f *= f
    tail = 2*f/(1-f*a)
    top = None
    for i in range(parts):
        ratios = _ratios(I.of(Q(i, 2*parts), Q(i+1, 2*parts)))
        # Evaluate log monotonicity at the endpoints. Interval evaluation of
        # the alternating polynomial itself would leave avoidable dependency.
        hs = [_ln1p(I(v.a, v.b)+I(0, tail.b)) for v in (2*a*r for r in ratios)]
        bound = (3*hs[1]-3*hs[2]+hs[3]-hs[0]).b
        top = bound if top is None else max(top, bound)
    difference = I.of(t1)*I(top, top)-I.of(t0)*_exchange(t0, u)
    fine = _ln1p(I.of(Q(5, 27)))+difference/I.of(t1-t0)
    return Q(min(fine.b, coarse.b), SCALE)
