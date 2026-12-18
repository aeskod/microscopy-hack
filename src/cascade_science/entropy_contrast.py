"""Maxwell differences with specified neutral reference and no extrapolation."""
from bisect import bisect_right
from fractions import Fraction as Q

import numpy as np
from scipy.interpolate import make_interp_spline

from .charge_comparison import KB


class Curve:
    """A piecewise linear experimental trace, in meV or meV per unit filling."""

    def __init__(self, t, x, y, derivative=False):
        self.x = np.asarray(x, float)
        self.y = np.asarray(y, float)
        self.t = float(t)
        self.derivative = bool(derivative)
        if (self.x.ndim != 1 or len(self.x) < 2 or self.x.shape != self.y.shape or
                not (np.isfinite(self.t) and self.t > 0 and self.x[0] <= 0 <= self.x[-1])
                or not np.isfinite(self.x+self.y).all() or min(np.diff(self.x)) <= 0):
            raise ValueError("Invalid axis, ordinates or temperature")
        s = make_interp_spline(self.x, self.y, k=1)
        self.mu = s.antiderivative() if derivative else s
        self.area = self.mu.antiderivative()

    def relative(self, x, origin=0., scale=1., integrate=False):
        """Evaluate u relative to a chosen origin, or its primitive from that origin."""
        p = origin+np.asarray(x)*scale
        left, right = self.x[0], self.x[-1]
        if not (np.isfinite(p).all() and left <= origin <= right and
                np.all((left <= p) & (p <= right)) and scale > 0):
            raise ValueError("Requested filling not covered")
        if integrate:
            return (self.area(p)-self.area(origin))/scale-np.asarray(x)*self.mu(origin)
        return self.mu(p)-self.mu(origin)


class ExactLine:
    """Independent rational interpolation at fixed nodes only, with signed primitives."""

    def __init__(self, curve):
        self.t = KB*Q(str(curve.t))
        self.x = tuple(Q(str(x)) for x in curve.x)
        self.y = tuple(Q(str(y)) for y in curve.y)
        self.derivative = curve.derivative
        # Prefix of both primitives from the left endpoint, before neutral reference.
        self.first, self.second = [Q(0)], [Q(0)]
        self.slopes = []
        for j, x in enumerate(self.x[:-1]):
            h = self.x[j+1]-x
            self.slopes.append((self.y[j+1]-self.y[j])/h)
            _, f, g = self._at(j, h)
            self.first.append(f)
            self.second.append(g)
        self.zero = self.raw(Q(0))

    def _at(self, j, h):
        y, s = self.y[j], self.slopes[j]
        return (y+h*s, self.first[j]+h*(y+h*s/2),
                self.second[j]+h*(self.first[j]+h*(y/2+h*s/6)))

    def raw(self, x):
        if not isinstance(x, (Q, int)) or not self.x[0] <= x <= self.x[-1]:
            raise ValueError("Expected a covered rational filling")
        j = min(bisect_right(self.x, x)-1, len(self.x)-2)
        return self._at(j, x-self.x[j])

    def relative(self, x, integrate=False):
        i = int(self.derivative)
        if integrate:
            return self.raw(x)[i+1]-self.zero[i+1]-x*self.zero[i]
        return self.raw(x)[i]-self.zero[i]


def oriented(lo, hi, x, sign=1, integrate=False):
    """The negative side is reported with reversed charge and potential signs."""
    if sign not in (-1, 1):
        raise ValueError("Use one charge orientation")
    z = (hi.relative(sign*x, integrate=integrate)-lo.relative(sign*x, integrate=integrate))
    return z if integrate else sign*z


def steps(lo, hi, count, sign=1):
    if not (isinstance(lo, ExactLine) and isinstance(hi, ExactLine) and lo.t < hi.t):
        raise ValueError("Ordered temperatures and rational interpolation are required")
    area = [oriented(lo, hi, k, sign, True) for k in range(count+1)]
    return [(area[k]-area[k+1])/(hi.t-lo.t) for k in range(count)]


def second_difference(values):
    a, b, c = values
    return a-2*b+c
