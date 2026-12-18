"""Sharp uniform error for the increment relaxation and calibrated outer bounds."""
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import accumulate, combinations, product

from .charge_comparison import span


@dataclass(frozen=True)
class Support:
    lo: Q
    hi: Q

    def __post_init__(self):
        if not (isinstance(self.lo, Q) and isinstance(self.hi, Q) and self.lo <= self.hi):
            raise ValueError("Expected two ordered rational numbers")

    def __sub__(self, other):
        return Support(self.lo-other.hi, self.hi-other.lo)


def box_slopes(xs, t, gap, *, shift=Q(0), stretch=Q(0), bins=(1, 1), j=0):
    """Outer bounds on consecutive differences for x_actual = o + b*x_nominal."""
    if (len(xs) < 2 or not all(isinstance(x, Q) for x in xs)
            or not (0 < xs[0] < xs[-1] < 1 and 0 <= shift < 1 and 0 <= stretch < 1)
            or not all(type(n) is int and 1 <= n <= 1024 for n in bins)):
        raise ValueError("Use ordered rational nodes, positive scale and valid subdivisions")
    l, h = -shift+(1-stretch)*xs[0], shift+(1+stretch)*xs[-1]
    if l <= 0 or h >= 1:
        raise ValueError("A registration crosses an integer filling")

    def boxes(r, n):
        return [(r*Q(2*i-n, n), r*Q(2*(i+1)-n, n)) for i in range(n)] if r else [(Q(0), Q(0))]

    for (a, b), (c, d) in product(boxes(shift, bins[0]), boxes(stretch, bins[1])):
        lower = [a+(1+c)*x for x in xs]
        upper = [b+(1+d)*x for x in xs]
        edges = []
        for i, (x, y) in enumerate(zip(upper[:-1], lower[1:], strict=True)):
            if x >= y:
                raise ValueError("Subdivide the calibration box more finely")
            u = span(x, y, t, gap, j+4, 4-j).fractions()[0]
            v = span(lower[i], upper[i+1], t, gap, j+4, 4-j).fractions()[1]
            edges.append(Support(u, v))
        yield edges


def curvature_bounds(xs, t, gap, **settings):
    if len(xs) != 3 or 2*xs[1] != xs[0]+xs[-1]:
        raise ValueError("Use three equidistant nodes")
    bounds = [right-left for left, right in box_slopes(xs, t, gap, **settings)]
    return Support(min(b.lo for b in bounds), max(b.hi for b in bounds))


def independent_edges(xs, t, gap, **settings):
    rows = list(box_slopes(xs, t, gap, **settings))
    return [Support(min(b.lo for b in col), max(b.hi for b in col))
            for col in zip(*rows, strict=True)]


@dataclass(frozen=True)
class Fit:
    error: Q
    slope: Q
    closest: tuple[Q, ...]
    above: tuple[int, int]
    below: tuple[int, int]


def minimax(xs, data, limits):
    """Infimum of max_i |y_i-data_i| allowing the same unrestricted slope on every edge.

    All arithmetic and a witness of feasibility are rational. The edge relaxation
    permits different extremizing cell spectra on different edges.
    """
    if (not len(xs) == len(data) == len(limits)+1 >= 2 or
            not all(isinstance(v, Q) for v in (*xs, *data))
            or any(x >= y for x, y in zip(xs[:-1], xs[1:], strict=True))):
        raise ValueError("Check node ordering and rational data")
    low = list(accumulate((b.lo for b in limits), initial=Q(0)))
    high = list(accumulate((b.hi for b in limits), initial=Q(0)))
    pairs = []
    for i, j in combinations(range(len(xs)), 2):
        h, z = xs[j]-xs[i], data[j]-data[i]
        pairs.append(((z-high[j]+high[i])/h, (z-low[j]+low[i])/h, 2/h, (i, j)))
    case = max(((a-b)/(c+d), p, q) for a, _, c, p in pairs for _, b, d, q in pairs)
    err = max(Q(0), case[0])
    lower = max(a-err*c for a, b, c, p in pairs)
    upper = min(b+err*c for a, b, c, p in pairs)
    if lower > upper:
        raise ArithmeticError("Disjoint slope intervals")
    slope = (lower+upper)/2
    # Reachable intervals along the chain, followed by an exact backward realization.
    path = [Support(data[0]-err, data[0]+err)]
    for k, b in enumerate(limits):
        shift = slope*(xs[k+1]-xs[k])
        path.append(Support(max(path[-1].lo+shift+b.lo, data[k+1]-err),
                            min(path[-1].hi+shift+b.hi, data[k+1]+err)))
    values = [path[-1].lo]
    for k in reversed(range(len(limits))):
        x = values[-1]-slope*(xs[k+1]-xs[k])
        values.append(max(path[k].lo, x-limits[k].hi))
        if values[-1] > min(path[k].hi, x-limits[k].lo):
            raise ArithmeticError("No extremizer in the indicated tube")
    return Fit(err, slope, tuple(reversed(values)), case[1], case[2])


def check_lp(xs, data, limits, fit, tol=1.e-7):
    """Independent LP in the original nodal variables. No all-pairs constraints."""
    import numpy as np
    from scipy.optimize import linprog

    n = len(xs)
    identity = np.eye(n+2)
    lhs, rhs = [], []
    for i in range(n):
        for s in (1, -1):
            lhs.append(s*identity[i]-identity[-1])
            rhs.append(s*float(data[i]))
    for i, b in enumerate(limits):
        u = identity[i+1]-identity[i]-float(xs[i+1]-xs[i])*identity[-2]
        lhs.extend([u, -u])
        rhs.extend([float(b.hi), -float(b.lo)])
    opts = dict(primal_feasibility_tolerance=1.e-9, dual_feasibility_tolerance=1.e-9)

    def solve(ceiling):
        return linprog(identity[-1], A_ub=lhs, b_ub=rhs, options=opts, method="highs",
                       bounds=[(None, None)]*(n+1)+[(0, ceiling)])

    ref = solve(None)
    if not ref.success or abs(ref.fun-float(fit.error)) >= tol:
        raise ArithmeticError("Linear program and exact witness disagree")
    if float(fit.error) >= tol and solve(float(fit.error)-tol).status != 2:
        raise ArithmeticError("LP did not reject the tighter threshold")
    return ref.fun
