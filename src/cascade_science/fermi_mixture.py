"""Voltage error certificates for positive mixtures of Fermi occupations.

Numerical linear programming proposes a separating combination or a mixture.
Only integer/rational checks of the proposals are used for bounds.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import comb

import numpy as np
from scipy.optimize import linprog
from scipy.special import expit

from .ipt_box import I, SCALE, exp_interval


def _shift(p):
    """Integer coefficients of P(1+x), in ascending powers."""
    return [sum(comb(i, j)*p[i] for i in range(j, len(p))) for j in range(len(p))]


def positive(p, limit=128):
    """Certify P(y)>0, y>0, by rational subdivision and Descartes' rule.

    Returns the number of checked intervals. Returns zero if undecided or false.
    """
    if not p or any(type(v) is not int for v in p):
        raise ValueError("Expected integer coefficients")
    pending = [p]
    count = 0
    while pending:
        count += 1
        if count > limit:
            return 0
        v = pending.pop()
        nz = [k for k, a in enumerate(v) if a]
        if not nz or v[nz[0]] < 0 or v[nz[-1]] < 0:
            return 0
        bad = [i for i, a in enumerate(v) if a < 0]
        if not bad:
            continue
        j = bad[len(bad)//2]
        l = max(k for k in range(j) if v[k] > 0)
        h = min(k for k in range(j+1, len(v)) if v[k] > 0)
        # Scale only affects speed. A positive dyadic maps (0,infinity) to itself.
        exponent = (v[l].bit_length()-v[h].bit_length())//(h-l)
        base = min(0, exponent*(len(v)-1))
        q = [a << (k*exponent-base) for k, a in enumerate(v)]
        if sum(q) <= 0:
            return 0
        # q(1+z) and (1+z)^n q(1/(1+z)), z>0. The shared endpoint was checked above.
        pending.extend((_shift(q), _shift(q[::-1])))
    return count


def polynomial(a, c, bound):
    """Multiply B−sum c_i a_i/(a_i+y) by its positive common denominator."""
    if not isinstance(bound, Q) or len(a) != len(c):
        raise ValueError("Expected a rational bound and paired factors")
    d, p = [1], [bound.numerator]
    for v, weight in zip(a, c, strict=True):
        if type(v) is not int or v <= 0 or type(weight) is not int:
            raise ValueError("Invalid rounded factor or coefficient")
        u = v*weight*bound.denominator
        p = [v*x+y-u*z for x, y, z in zip(p+[0], [0]+p, d+[0], strict=True)]
        d = [v*x+y for x, y in zip(d+[0], [0]+d, strict=True)]
    return p


def logistic(argument):
    if argument > 0:
        return 1-logistic(-argument)
    a = exp_interval(I.of(argument))
    return a/(1+a)


def _fermi(x, e):
    """x/(x+e) by ratio of big integers, including when both exceed SCALE."""
    if x.a <= 0 or e.a <= 0:
        raise ArithmeticError("Need positive exponentials")
    return I(SCALE*x.a//(x.a+e.b), -((-SCALE*x.b)//(x.b+e.a)))


@dataclass(frozen=True)
class Trace:
    t: Q
    nu: tuple[Q, ...]
    mu: tuple[Q, ...]
    mass: int | None = 8

    def __post_init__(self):
        if (len(self.nu) != len(self.mu) or not 2 <= len(self.nu) <= 160 or
                not isinstance(self.t, Q) or self.t <= 0 or
                not all(isinstance(p, Q) for p in (*self.nu, *self.mu)) or
                any(x >= y for x, y in zip(self.nu[:-1], self.nu[1:], strict=True)) or
                self.mass is not None and (type(self.mass) is not int or self.mass <= 0 or
                                           2*max(map(abs, self.nu)) >= self.mass)):
            raise ValueError("Check trace, increasing fillings, mass and energy units")

    def steepness(self):
        """Infimum horizontal error necessary for monotonicity at the sampled rows."""
        return max(Q(0), max((a-b)/2 for i, a in enumerate(self.mu) for b in self.mu[i+1:]))

    def dual(self, error, coeff):
        """Any curve at most error away must violate the certified linear inequality."""
        if (not isinstance(error, Q) or error < 0 or len(coeff) != len(self.nu)
                or any(type(v) is not int for v in coeff)):
            raise ValueError("Expected rational voltage error and integer witness")
        x = sum(p*v for p, v in zip(self.nu, coeff, strict=True))
        if self.mass is None:
            if sum(coeff) or x <= 0:
                return 0
            bound = Q(0)
        else:
            bound = x/self.mass+Q(sum(coeff), 2)
        part = [(m+(error if v > 0 else -error), v)
                for m, v in zip(self.mu, coeff, strict=True) if v]
        if not part:
            return 0
        ref = min(y for y, _ in part)
        a = []
        for y, v in part:
            # For v positive round the occupation up. For v negative round down.
            value = exp_interval(I.of((y-ref)/self.t))
            factor = SCALE >> 56
            a.append(-((-value.b)//factor) if v > 0 else value.a//factor)
        return positive(polynomial(a, [v for y, v in part], bound))

    def primal(self, error, levels, weights, offset):
        """A discrete measure witnesses feasibility within the proposed error."""
        if (not isinstance(error, Q) or error < 0 or not isinstance(offset, Q)
                or not all(isinstance(x, Q) for x in (*levels, *weights))
                or not weights or len(levels) != len(weights) or min(weights) <= 0):
            raise ValueError("Malformed discrete mixture")
        if self.mass is not None and (sum(weights) != self.mass or 2*offset != self.mass):
            return False
        ref = min(min(self.mu)-error, min(levels))
        factors = [(exp_interval(I.of((e-ref)/self.t)), I.of(w))
                   for e, w in zip(levels, weights, strict=True)]
        for m, v in zip(self.mu, self.nu, strict=True):
            target = I.of(v+offset)
            for sign in (-1, 1):
                x = exp_interval(I.of((m+sign*error-ref)/self.t))
                charge = sum(w*_fermi(x, e) for e, w in factors)
                if (sign*(charge-target)).a <= 0:
                    return False
        return True


def _grid(mu, spacing):
    return np.linspace(min(mu)-13., max(mu)+13., int(np.ceil((np.ptp(mu)+26)/spacing))+1)


def _free_dual(kp, km, nu):
    # Normalize the columns by a positive difference to resolve both vanishing tails.
    low, high = np.min(km, axis=0), np.max(kp, axis=0)
    if np.any(high <= low):
        return None
    left = ((kp-low)/(high-low)).T
    right = ((km-low)/(high-low)).T
    z = np.ones_like(nu)
    a = np.column_stack((left, -right, np.ones(len(low))))
    c = np.r_[0.*z, 0.*z, -1.]
    ab = np.vstack((a, np.r_[-nu, nu, 1.]))
    eq = np.array([np.r_[z, z, 0.], np.r_[z, -z, 0.]])
    res = linprog(c, A_ub=ab, b_ub=np.zeros(len(ab)), A_eq=eq, b_eq=[1., 0.],
                  bounds=[(0., None)]*(2*len(z))+[(None, None)], **_options())
    if not res.success or res.fun >= 0:
        return None
    return res.x[:len(nu)]-res.x[len(nu):-1]


def _options():
    return dict(method="highs-ds", options={"primal_feasibility_tolerance": 1.e-9,
                                            "dual_feasibility_tolerance": 1.e-9})


def _round(coeff, free):
    c = [int(round(x*10**12)) for x in coeff]
    if free:
        c[int(np.argmax(np.abs(c)))] -= sum(c)
    return c


def propose(trace, error, spacing=.18):
    """Return a verified witness, or None if the finite LP provided no proof."""
    nu = np.array(trace.nu, float)
    mu = np.array([float(x/trace.t) for x in trace.mu])
    grid = _grid(mu, spacing)
    eps = float(error/trace.t)
    x = mu[:, None]-grid
    kp, km = expit(x+eps), expit(x-eps)
    unit = np.ones(len(nu))
    free = trace.mass is None
    y = nu if free else nu+trace.mass/2
    # Rows: sum K_plus*w - offset >= nu+s, sum K_minus*w - offset <= nu−s.
    mat = np.vstack((np.column_stack((-kp, unit, unit)), np.column_stack((km, -unit, unit))))
    eq = None if free else np.r_[np.ones(len(grid)), 0., 0.][None, :]
    rhs = None if free else [float(trace.mass)]
    bounds = [(0., None)]*len(grid)+([(-1000., 1000.)] if free else [(0., 0.)])+[(None, None)]
    res = linprog(np.r_[np.zeros(len(grid)+1), -1.], A_ub=mat, b_ub=np.r_[-y, y],
                  A_eq=eq, b_eq=rhs, bounds=bounds, **_options())
    if res.success and res.fun < 0:
        i = np.flatnonzero(res.x[:-2] > 0.)
        if len(i):
            levels = [Q(float(grid[k]))*trace.t for k in i]
            weights = [Q(float(res.x[k])) for k in i]
            if not free:
                weights = [trace.mass*w/sum(weights) for w in weights]
            offset = Q(float(res.x[-2])) if free else Q(trace.mass, 2)
            if trace.primal(error, levels, weights, offset):
                return dict(case="primal", offset=str(offset), levels=list(map(str, levels)),
                            weights=list(map(str, weights)))
    if free:
        c = _free_dual(kp, km, nu)
    elif res.success:
        p, q = np.split(-res.ineqlin.marginals, 2)
        c = p-q
    else:
        c = None
    if c is not None:
        coeff = _round(c, free)
        nodes = trace.dual(error, coeff)
        if nodes:
            return dict(case="dual", coefficients=coeff, nodes=nodes)
    return None
