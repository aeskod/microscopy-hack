"""Eliminate two arbitrary affine hot-potential parameters from quantile inequalities."""
from fractions import Fraction as Q

import numpy as np

from .thermal_bridge import Box, _Search, cdf, violation


def secant(hot, error, i, j):
    """Strict lower bound for the total hot slope by monotonicity of the quantile."""
    if not (type(i) is int and type(j) is int and 0 <= i < j < len(hot.x)):
        raise ValueError("Invalid monotonicity pair")
    return (hot.u[i]-hot.u[j]-2*error)/(hot.x[j]-hot.x[i])


def best_secant(curve, error):
    x, u = np.array(curve.x, float), np.array(curve.u, float)
    i, j = np.triu_indices(len(x), 1)
    k = np.argmax((u[i]-u[j]-2*float(error))/(x[j]-x[i]))
    return [int(i[k]), int(j[k])]


def _bound(cold, hot, left, right, error, mass, beta, side, index, value):
    """Prove a bound d+h*q<value (or >value if reflected).

    beta is an independently proved lower bound on L+h. The auxiliary
    slope merely sets the worst allowed hot span in the tail estimate.
    It cancels out of every CDF argument against the shift below.
    """
    if side not in ("above", "below") or type(index) is not int or not 0 <= index < len(hot.x):
        raise ValueError("Invalid row or orientation")
    h0 = beta-left
    bound = Box(left, right, error, mass, hlo=h0, hhi=h0)
    d = value-h0*hot.x[index]
    if side == "above":
        margin = violation(cold, hot, bound, index, d)
    else:
        margin = violation(cold.flip(), hot.flip(), bound, len(hot.x)-1-index, -d)
    if margin is None or margin <= 0:
        raise ArithmeticError("Insufficient affine bound")
    return margin


def replay(cold, hot, left, right, error, mass, proof):
    """Replay a chain of successively stronger slope restrictions."""
    if (not all(isinstance(v, Q) for v in (left, right, error)) or left < 0 or
            left > right or error < 0):
        raise ValueError("Invalid cold field bounds")
    beta = secant(hot, error, *proof["pair"])
    lower, upper = beta-right, None
    cache = {}
    for step in proof["steps"]:
        i, j = step["lower"], step["upper"]
        y, z = Q(step["y"]), Q(step["z"])
        for side, row, v in (("below", i, y), ("above", j, z)):
            key = side, row, v
            if key not in cache:
                cache[key] = _bound(cold, hot, left, right, error, mass, beta, side, row, v)
        # y < d+h*q_i and d+h*q_j < z. Both are strict.
        dx = hot.x[i]-hot.x[j]
        if dx == 0:
            if y >= z:
                return min(cache.values())
        elif dx > 0:
            lower = max(lower, (y-z)/dx)
        else:
            upper = (y-z)/dx if upper is None else min(upper, (y-z)/dx)
        if upper is not None and lower >= upper:
            return min(cache.values())
        beta = max(beta, left+lower)
    raise ArithmeticError("Affine parameters are still possible")


def _limits(cold, hot, left, right, error, mass, beta, allowed):
    """Upper constraints on d+h*q_j. A finite search range can only weaken the test."""
    h0 = beta-left
    scan = _Search(cold, hot, Box(left, right, error, mass, hlo=h0, hhi=h0), len(hot.x))
    y = np.array(hot.x, float)[allowed]
    z = scan.z[allowed]-float(h0)*y[:, None]/scan.t
    weight = scan.weight
    target = scan.target[allowed]
    if scan.free:
        loss = scan.loss[allowed]
        width = scan.width[allowed]

    def positive(w):
        s = w/scan.t
        b = cdf(z+s[:, None], scan.alpha)@weight-target
        if scan.free:
            r = loss+np.exp(np.minimum(-z[:, 0]-s, 60.))
            b = np.where(r < 1, b-width*r/np.maximum(1-r, 1.e-60), -1.e8)
        return b > 5.e-5

    lo, hi = np.full(len(y), -128.), np.full(len(y), 128.)
    valid = positive(hi)
    for _ in range(21):
        mid = .5*(lo+hi)
        use = positive(mid)
        lo, hi = np.where(use, lo, mid), np.where(use, mid, hi)
    return np.where(valid, hi+.0002, np.inf)


def propose(cold, hot, left, right, error, mass=None, rows=65):
    """Search for two-point restrictions whose intersection in h is empty."""
    pair = best_secant(hot, error)
    beta = secant(hot, error, *pair)
    lower, upper = beta-right, None
    steps = []
    js = np.unique(np.linspace(0, len(hot.x)-1, min(rows, len(hot.x))).round().astype(int))
    x = np.array(hot.x, float)[js]
    dx = x[:, None]-x[None, :]
    cflip, hflip = cold.flip(), hot.flip()
    for _ in range(6):
        hi = _limits(cold, hot, left, right, error, mass, beta, js)
        lo = -_limits(cflip, hflip, left, right, error, mass, beta, len(hot.x)-1-js)
        d = lo[:, None]-hi[None, :]
        same = np.argmax(lo-hi)
        if lo[same] >= hi[same]:
            extremal = [(same, same)]
        else:
            slopes = d/np.where(dx == 0, 1., dx)
            a = np.argmax(np.where(dx > 0, slopes, -np.inf))
            b = np.argmin(np.where(dx < 0, slopes, np.inf))
            extremal = [np.unravel_index(k, dx.shape) for k in (a, b)]
        original = beta
        for p, r in extremal:
            if not np.isfinite(d[p, r]):
                continue
            i, j = int(js[p]), int(js[r])
            y, z = (Q(round(v*10**7), 10**7) for v in (lo[p], hi[r]))
            step = dict(lower=i, y=str(y), upper=j, z=str(z))
            if i == j:
                if y >= z:
                    return dict(pair=pair, steps=steps+[step])
                continue
            slope = (y-z)/(hot.x[i]-hot.x[j])
            if i > j and slope > lower:
                lower = slope
                steps.append(step)
            elif i < j and (upper is None or slope < upper):
                upper = slope
                steps.append(step)
            if upper is not None and lower >= upper:
                return dict(pair=pair, steps=steps)
        beta = max(beta, left+lower)
        if beta <= original+Q(".005") or mass is not None:
            break
    return None
