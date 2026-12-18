"""Independent bounds for the two-quartet charge contrast."""

import math
import platform
from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN

import numpy as np
import scipy
from scipy.optimize import brentq, differential_evolution

KB = 0.08617333262
T0 = KB * 11.40675
T1 = KB * 40.75045
U_MIN = 23.095
R = T1 / T0
COEFFICIENTS = (
    (1, 16, 36, 16, 1),
    (4, 24, 24, 4),
    (6, 16, 6),
    (4, 4),
    (1,),
)
CONTRAST = np.array([-1, 3, -3, 1])
DOWN = Context(prec=34, rounding=ROUND_FLOOR)
UP = Context(prec=34, rounding=ROUND_CEILING)
NEAREST = Context(prec=34, rounding=ROUND_HALF_EVEN)
ZERO = Decimal(0)
ONE = Decimal(1)


@dataclass(frozen=True)
class Interval:
    lo: Decimal
    hi: Decimal

    def __add__(self, other):
        other = point(other)
        return Interval(DOWN.add(self.lo, other.lo), UP.add(self.hi, other.hi))

    def __sub__(self, other):
        other = point(other)
        return Interval(DOWN.subtract(self.lo, other.hi), UP.subtract(self.hi, other.lo))

    def __mul__(self, other):
        other = point(other)
        pairs = tuple((a, b) for a in (self.lo, self.hi) for b in (other.lo, other.hi))
        return Interval(
            min(DOWN.multiply(a, b) for a, b in pairs),
            max(UP.multiply(a, b) for a, b in pairs),
        )

    def __truediv__(self, other):
        other = point(other)
        assert other.lo > ZERO
        return self * Interval(DOWN.divide(ONE, other.hi), UP.divide(ONE, other.lo))

    def power(self, exponent):
        if exponent < 0:
            return point(ONE) / self.power(-exponent)
        result = point(ONE)
        base = self
        while exponent:
            if exponent % 2:
                result = result * base
            exponent //= 2
            if exponent:
                base = base * base
        return result

    def sqrt(self):
        lo = NEAREST.next_minus(NEAREST.sqrt(self.lo))
        hi = NEAREST.next_plus(NEAREST.sqrt(self.hi))
        assert lo >= ZERO and UP.multiply(lo, lo) <= self.lo
        assert DOWN.multiply(hi, hi) >= self.hi
        return Interval(lo, hi)

    def ln(self):
        assert self.lo > ZERO
        return Interval(
            NEAREST.next_minus(NEAREST.ln(self.lo)),
            NEAREST.next_plus(NEAREST.ln(self.hi)),
        )

    def exp(self):
        return Interval(
            NEAREST.next_minus(NEAREST.exp(self.lo)),
            NEAREST.next_plus(NEAREST.exp(self.hi)),
        )


def point(value):
    if isinstance(value, Interval):
        return value
    value = Decimal(value)
    return Interval(value, value)


def polynomials_interval(z):
    x = z.power(2)
    polynomials = []
    for coefficients in COEFFICIENTS:
        value = point(0)
        for coefficient in reversed(coefficients):
            value = value * x + coefficient
        polynomials.append(value)
    return polynomials


def cooling_interval(value, ratio):
    def endpoint(value):
        if value in (ZERO, ONE):
            return point(value)
        return (point(value).ln() * ratio).exp()

    return Interval(endpoint(value.lo).lo, endpoint(value.hi).hi)


def mixing_interval(z, y):
    p = polynomials_interval(z)
    mixing_zero = point(1)
    for k in range(1, 5):
        mixing_zero += p[k] * 2 / p[0] * y.power(k*k) * z.power(k)
    corrections = [mixing_zero.ln()]
    for j in range(1, 4):
        v = (p[j - 1] / p[j + 1]).sqrt()
        neighbors = y * 2 * (p[j - 1] * p[j + 1]).sqrt() / p[j]
        low = point(1) + neighbors
        high = low
        for k in range(-4, 5):
            delta = k - j
            if abs(delta) >= 2:
                magnitude_cost = 2 * max(0, -k)
                high += (p[abs(k)] / p[j] * y.power(delta*delta)
                         * z.power(magnitude_cost) * v.power(delta))
        corrections.append(Interval(low.ln().lo, high.ln().hi))
    return combine(corrections)


def combine(values):
    return sum((value * int(coefficient) for value, coefficient
                in zip(values, CONTRAST)), start=point(0))


def canonical_interval(z):
    return combine([p.ln() for p in polynomials_interval(z)[:4]])


def bisect(interval):
    middle = NEAREST.divide(NEAREST.add(interval.lo, interval.hi), Decimal(2))
    if not interval.lo < middle < interval.hi:
        raise ArithmeticError("Cannot bisect interval")
    return Interval(interval.lo, middle), Interval(middle, interval.hi)


def certify():
    kb = point("0.08617333262")
    t0 = kb * point("11.40675")
    t1 = kb * point("40.75045")
    ratio = t1 / t0
    factor0 = t0 / (t1 - t0)
    factor1 = t1 / (t1 - t0)
    y_max = (point("-23.095") / (t1 * 2)).exp()
    target = Decimal("0.215845")

    def mixing_secant(z, y):
        return (factor1 * mixing_interval(z, y)
                - factor0 * mixing_interval(cooling_interval(z, ratio),
                                            cooling_interval(y, ratio)))

    def canonical_secant(z):
        return (factor1 * canonical_interval(z)
                - factor0 * canonical_interval(cooling_interval(z, ratio)))

    z_at_limit = point(0)
    limit = canonical_interval(z_at_limit) + mixing_secant(z_at_limit, y_max)
    finite_z = (point(-40) / t1).exp()
    finite = canonical_secant(finite_z) + mixing_secant(finite_z, y_max)
    print("certified y max", y_max)
    print("interval for limit d -> infinity, U = U_min", limit)
    print("interval for d = 40, U = U_min", finite)
    pending = [(Interval(ZERO, ONE), Interval(ZERO, y_max.hi))]
    n_accepted = 0
    max_accepted = ZERO
    while pending:
        z, y = pending.pop()
        # H decreases in z, and the canonical secant is at most H at the hot end.
        bound = canonical_interval(point(z.lo)) + mixing_secant(z, y)
        if bound.hi <= target:
            n_accepted += 1
            max_accepted = max(max_accepted, bound.hi)
            continue
        width_z = UP.subtract(z.hi, z.lo)
        relative_y = UP.divide(UP.subtract(y.hi, y.lo), y_max.hi)
        if width_z >= UP.divide(relative_y, Decimal(8)):
            pending.extend((child, y) for child in bisect(z))
        else:
            pending.extend((z, child) for child in bisect(y))
    print("certified upper bound", target, "accepted boxes", n_accepted,
          "max box bound", max_accepted)

    variable_z0, variable_z1 = point(1), (point(-40) / t1).exp()
    variable_canonical = (factor1 * canonical_interval(variable_z1)
                          - factor0 * canonical_interval(variable_z0))
    variable_mixing = (factor1 * mixing_interval(variable_z1, y_max)
                       - factor0 * mixing_interval(variable_z0, cooling_interval(y_max, ratio)))
    print("varying d, d0 = 0 and d1 = 40, fixed charge", variable_canonical)
    print("varying d, d0 = 0 and d1 = 40, average charge with U = U_min",
          variable_canonical + variable_mixing)
    print("canonical A at z = 0.4", canonical_secant(point("0.4")))
    print("canonical A at z = 1", canonical_secant(point(1)))
    print("average-charge A at z = 1, U = U_min",
          canonical_secant(point(1)) + mixing_secant(point(1), y_max))


def polynomials(z):
    return np.array([np.polynomial.polynomial.polyval(z*z, p) for p in COEFFICIENTS])


def canonical(z):
    return CONTRAST @ np.log(polynomials(z)[:4])


def mixing(z, y):
    p = polynomials(z)
    charges = np.arange(-4, 5)
    corrections = []
    for j in range(4):
        offsets = charges - j
        magnitude_cost = np.abs(charges) - j - int(j > 0) * offsets
        weights = p[np.abs(charges)] / p[j] * y**(offsets**2) * z**magnitude_cost
        shift = (
            brentq(lambda shift: offsets @ (weights * np.exp(shift*offsets)), -4, 4)
            if y > 0 and j > 0 else 0
        )
        corrections.append(np.log(weights @ np.exp(shift*offsets)))
    return CONTRAST @ corrections


def secant(z, y=0):
    return (T1 * (canonical(z) + mixing(z, y))
            - T0 * (canonical(z**R) + mixing(z**R, y**R))) / (T1 - T0)


def main():
    print(platform.python_version(), np.__version__, scipy.__version__)
    print(platform.platform())
    y_max = math.exp(-U_MIN / (2*T1))
    print("t0, t1, ratio, max y", T0, T1, R, y_max)
    for y in (0, y_max/2, y_max):
        print("y", y)
        for z in (0, .01, .05, .1, .2, .4, .6, .8, 1.):
            print(z, canonical(z), mixing(z, y), secant(z, y))
    for upper in (0, y_max):
        result = differential_evolution(
            lambda point: -secant(*point), [(0, 1), (0, upper)], seed=0, tol=1e-9
        )
        print("optimization", result.x, -result.fun)
    for z0, z1 in ((1., 0.), (0., 1.)):
        print("varying d, z0, z1, canonical A",
              z0, z1, (T1*canonical(z1) - T0*canonical(z0))/(T1-T0))


if __name__ == "__main__":
    main()
    certify()
