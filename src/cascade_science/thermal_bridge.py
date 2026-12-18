"""Necessary conditions for one positive density of states at two temperatures.

No energy mesh and no inverse deconvolution. We bound the heated distribution
using only ordered samples of the cold quantile. Positive and negative tails
are tested by reflecting both the voltages and fillings. Maximum voltage errors
are per row, independently at both temperatures.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from math import factorial, isqrt, pi

import numpy as np

from .ipt_box import I, ONE, SCALE, ZERO, exp_interval
from .rational_bounds import pi_bounds


def cdf(z, alpha):
    """Bridge CDF. z is an energy difference in units of k_B T_hot."""
    if not 0 < alpha < 1:
        raise ValueError("Ordered positive temperatures required")
    a = pi*float(alpha)
    return .5+np.arctan(np.tan(a/2)*np.tanh(.5*np.asarray(z)))/a


def _root(v):
    if v.a < 0:
        raise ArithmeticError("Negative radicand")
    return I(isqrt(v.a*SCALE), isqrt(v.b*SCALE)+1)


@lru_cache(maxsize=64)
def _constants(alpha):
    angle = I.of(*pi_bounds())*I.of(alpha)
    if not (0 < alpha <= Q(1, 2) and angle.b < 2*SCALE):
        raise ValueError("Proof kernel requires 0 < T_cold/T_hot <= 1/2")
    # Taylor through degree 44, |remainder| <= 2^45/45! for sine and cosine.
    s, c, p = ZERO, ZERO, ONE
    for k in range(45):
        if k % 2:
            s += (-1)**(k//2)*p
        else:
            c += (-1)**(k//2)*p
        p = angle*p/(k+1)
    pad = -((-(2**45)*SCALE)//factorial(45))
    return angle, s+I(-pad, pad), c+I(-pad, pad)


@lru_cache(maxsize=65536)
def _tail_grid(alpha, j):
    """Enclose 1-F(j/128), j>=0, by arctan on a half-angle."""
    if j == 0:
        return ONE/2
    a, s, c = _constants(alpha)
    x = exp_interval(I.of(Q(-j, 128)))
    v = x*s/(1+x*c)
    z = v/(1+_root(1+v*v))
    if z.a < 0 or z.b*2 > SCALE:
        raise ArithmeticError("Half-angle reduction failed")
    # arctan z between 22 and 23 terms of its alternating series.
    p, zz, acc = z, z*z, ZERO
    for k in range(22):
        acc += (-1)**k*(p/(2*k+1))
        p = p*zz
    return 2*I(acc.a, (acc+p/45).b)/a


def bridge_bound(z, alpha):
    """Rigorous CDF interval. Interpolation uses |F''|<=1/4.

    The proof assumes 0 < alpha <= 1/2. For alpha>1/2 the kernel is
    still valid, but the derivative and one-sided tail estimates differ.
    """
    if (not isinstance(z, Q) or not isinstance(alpha, Q)
            or not 0 < alpha <= Q(1, 2)):
        raise ValueError("A rational argument and 0 < ratio <= 1/2 are required")
    if z > 0:
        return 1-bridge_bound(-z, alpha)
    if -z >= 28:
        return I(0, _tail_grid(alpha, 28*128).b)
    p = -z*128
    j = p.__floor__()
    l, h = _tail_grid(alpha, j), _tail_grid(alpha, j+1)
    if p == j:
        return l
    t = I.of(p-j)
    u = (1-t)*l+t*h
    # Keep monotonicity at the tails. The pointwise interpolation error
    # is <= (1/8) * step^2 * t*(1-t) <= step^2/32.
    e = SCALE//(32*128**2)
    return I(max(0, h.a, u.a-e), min(SCALE, l.b, u.b+e))


@dataclass(frozen=True, slots=True)
class Samples:
    t: Q
    x: tuple[Q, ...]
    u: tuple[Q, ...]

    def __post_init__(self):
        if (not isinstance(self.t, Q) or self.t <= 0 or
                not 2 <= len(self.x) == len(self.u) or
                not all(isinstance(v, Q) for v in (*self.x, *self.u)) or
                any(a >= b for a, b in zip(self.x[:-1], self.x[1:], strict=True))):
            raise ValueError("Use ordered rational samples and positive energy temperature")

    def flip(self):
        return Samples(self.t, tuple(-v for v in self.x[::-1]), tuple(-v for v in self.u[::-1]))


@dataclass(frozen=True, slots=True)
class Box:
    """Closed field range, arbitrary relative zero. All energy units are meV.

    The hot coordinate may be (1+a) q + b for |a|<=stretch, |b|<=origin.
    An additional slope times nominal hot q can vary between hlo and hhi.
    The term L*b is absorbed into the unconstrained relative voltage zero.
    If mass=M, zero charge must correspond to exactly M/2 occupied states.
    If that offset is unknown, use None even if the mass is known.
    """
    left: Q
    right: Q
    error: Q
    mass: int | None = None
    stretch: Q = Q(0)
    origin: Q = Q(0)
    hlo: Q = Q(0)
    hhi: Q = Q(0)

    def __post_init__(self):
        if (not all(isinstance(y, Q) for y in (self.left, self.right, self.error, self.stretch,
                                               self.origin, self.hlo, self.hhi))
                or not 0 <= self.left <= self.right or not 0 <= self.stretch < 1
                or min(self.error, self.origin) < 0 or self.hlo > self.hhi
                or self.mass is not None and (type(self.mass) is not int or self.mass <= 0)):
            raise ValueError("Invalid field, mass, calibration or error range")


def _tail_penalty(first, span, width):
    """Upper bound on loss on the unobserved cold left tail.

    For s>=first and H>=span, S(s)/S(s-H)<=exp(-span)+exp(-first).
    Hence S(s) <= r/(1-r) * [F(s)-F(s-H)], r the latter upper bound.
    The integral of the bracket over all states is at most width.
    """
    if min(first, span) <= 0:
        return None
    r = sum(exp_interval(I.of(-min(s, Q(1024)))) for s in (span, first))
    if r.b >= SCALE:
        return None
    return I.of(width)*r/(1-r)


def violation(cold, hot, box, row, shift):
    """Lower bound on contradiction if the actual relative zero is >= shift.

    None or a nonpositive value is inconclusive. All samples, units, and
    coefficients here are rational. No numerical optimizer is trusted.
    """
    if (not isinstance(shift, Q) or type(row) is not int or not 0 <= row < len(hot.x)
            or not 0 < 2*cold.t <= hot.t):
        raise ValueError("Incompatible shift, index or temperature ratio")
    q = hot.x[row]
    h = hot.u[row]+shift-2*box.error+(box.hlo if q >= 0 else box.hhi)*q
    r = q-box.stretch*abs(q)

    def z(i):
        # No monotonicity of the noisy voltages is assumed.
        v = r-cold.x[i]
        return (h-cold.u[i]+v*(box.left if v >= 0 else box.right))/hot.t

    target = q+box.stretch*abs(q)+box.origin
    x0 = cold.x[0]
    if box.mass is None:
        span = (hot.u[row]-hot.u[0]-2*box.error+
                (box.left*(1-box.stretch)+box.hlo)*(q-hot.x[0]))/hot.t
        penalty = _tail_penalty(z(0), span, (1+box.stretch)*(q-hot.x[0]))
        if penalty is None:
            return None
        value = I.of(x0-target)-penalty
    else:
        if 2*max(abs(x0), abs(cold.x[-1])) >= box.mass:
            raise ValueError("Cold samples must be interior to the assumed charge range")
        half = Q(box.mass, 2)
        value = I.of(-half-target)+I.of(x0+half)*bridge_bound(z(0), cold.t/hot.t)
    alpha = cold.t/hot.t
    for i in range(1, len(cold.x)):
        value += I.of(cold.x[i]-cold.x[i-1])*bridge_bound(z(i), alpha)
    return Q(value.a, SCALE)


def verify(cold, hot, box, proof):
    """Both strict inequalities cover the whole real line of relative zeros."""
    d = Q(proof["shift"])
    left = violation(cold, hot, box, proof["up"], d)
    right = violation(cold.flip(), hot.flip(), box, proof["down"], -d)
    if left is None or right is None or min(left, right) <= 0:
        raise ArithmeticError("Not a separating pair")
    return left, right


class _Search:
    """Floating point search for a violating row; it cannot certify anything."""
    def __init__(self, cold, hot, box, maxrows):
        ids = np.unique(np.linspace(0, len(hot.x)-1, min(maxrows, len(hot.x))).round().astype(int))
        self.rows = ids
        self.t = float(hot.t)
        self.alpha = float(cold.t/hot.t)
        x = np.array(cold.x, float)
        u = np.array(cold.u, float)
        y = np.array(hot.x, float)[ids]
        w = np.array(hot.u, float)[ids]
        a, b, e = map(float, (box.left, box.right, box.error))
        stretch, origin = map(float, (box.stretch, box.origin))
        v = y[:, None]-stretch*abs(y[:, None])-x[None, :]
        h = w-2*e+np.where(y >= 0, float(box.hlo), float(box.hhi))*y
        self.z = (h[:, None]-u+np.where(v >= 0, a, b)*v)/self.t
        self.free = box.mass is None
        left = x[0] if self.free else -box.mass/2
        self.weight = np.diff(x, prepend=left)
        self.target = y+stretch*abs(y)+origin-left
        if self.free:
            span = (w-w[0]-2*e+(a*(1-stretch)+float(box.hlo))*(y-y[0]))/self.t
            self.loss = np.exp(np.minimum(-span, 60.))
            self.width = (1+stretch)*(y-y[0])

    def best(self, d):
        s = d/self.t
        f = cdf(self.z+s, self.alpha)@self.weight-self.target
        if self.free:
            r = self.loss+np.exp(np.minimum(-self.z[:, 0]-s, 60.))
            f = np.where(r < 1, f-self.width*r/np.maximum(1-r, 1.e-60), -1.e8)
        i = int(np.argmax(f))
        return f[i], int(self.rows[i])


def suggest(cold, hot, box, maxrows=96):
    """Find a common separator by monotonicity in the relative potential zero."""
    up = _Search(cold, hot, box, maxrows)
    down = _Search(cold.flip(), hot.flip(), box, maxrows)
    lo, hi, d = -256., 256., 0.
    for _ in range(25):
        a, i = up.best(d)
        b, j = down.best(-d)
        if min(a, b) > 8.e-5 or min(a, b) > 1.e-8 and hi-lo < .0001:
            return dict(shift=str(Q(round(d*10**8), 10**8)), up=i, down=j)
        if max(a, b) <= 0:
            return None
        if a < b:
            lo = d
        else:
            hi = d
        d = .5*(lo+hi)
    if min(a, b) <= 0:
        return None
    return dict(shift=str(Q(round((lo if a < b else hi)*10**8), 10**8)), up=i, down=j)
