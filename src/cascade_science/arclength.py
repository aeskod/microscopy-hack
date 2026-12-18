"""Bordered pseudo-arclength continuation with all internal variables retained."""
from dataclasses import dataclass
from warnings import catch_warnings, simplefilter

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve, svd
from scipy.optimize import brentq


@dataclass(frozen=True)
class Point:
    y: np.ndarray
    tangent: np.ndarray
    residual: float
    calls: int


def unit(x):
    n = np.linalg.norm(x)
    if not 0 < n < np.inf:
        raise ArithmeticError("Invalid direction")
    return x/n


def factor(matrix, normal):
    if matrix.shape != (len(normal)-1, len(normal)):
        raise ValueError("The number of variables must exceed that of equations by one")
    with catch_warnings():
        simplefilter("error", LinAlgWarning)
        try:
            return lu_factor(np.vstack((matrix, normal)))
        except LinAlgWarning as e:
            raise ArithmeticError("Singular border") from e


def intersect(problem, guess, normal, *, tol=3.e-10, maxit=18):
    """Solve the residual on the plane through guess with prescribed unit normal.

    problem(y) returns an object with residual .r and Jacobian .matrix().
    The hyperplane constraint is included in both residual and derivative.
    """
    if (guess.ndim != 1 or normal.shape != guess.shape or abs(np.linalg.norm(normal)-1) > 1.e-8
            or not 0 < tol < 1 or maxit < 1):
        raise ValueError("Invalid plane or tolerance")
    y = guess.copy()
    jac = lu = None
    current = problem(y)
    calls = 1

    def value(y, point):
        val = np.r_[point.r, (y-guess)@normal]
        if not np.isfinite(val).all() or val.shape != y.shape:
            raise ArithmeticError("Invalid bordered residual")
        return val

    for i in range(maxit+1):
        r = value(y, current)
        norm = max(abs(r))
        if norm <= tol:
            # Recompute the derivative at the returned point even in chord mode.
            jac = current.matrix()
            v = unit(lu_solve(factor(jac, normal), np.r_[np.zeros(len(y)-1), 1.]))
            if v@normal <= 0 or max(abs(jac@v)) > 2.e-8:
                raise ArithmeticError("Invalid oriented tangent")
            return Point(y, v, norm, calls)
        if i == maxit:
            break
        if lu is None or i in (4, 9, 14):
            lu = factor(current.matrix(), normal)
        diff = lu_solve(lu, -r)
        for mult in (1., .5, .25, .125, .0625, .03125):
            z = y+mult*diff
            try:
                calls += 1
                point = problem(z)
                if max(abs(value(z, point))) < norm:
                    y, current = z, point
                    break
            except (ArithmeticError, ValueError):
                pass
        else:
            lu = None
            # Some problems store the current parameter outside the evaluation.
            current = problem(y)
            calls += 1
    raise ArithmeticError(f"Bordered corrector stalled at {norm:g}")


def advance(problem, origin, ds, *, cuts=10, min_cos=.75, **kwargs):
    """Advance with a local angle and displacement guard against branch switching."""
    if not 0 < ds < np.inf or not 0 < min_cos < 1 or cuts < 0:
        raise ValueError("Invalid continuation controls")
    direction = origin.tangent
    failure = None
    for k in range(cuts+1):
        step = ds*.5**k
        try:
            trial = intersect(problem, origin.y+step*direction, direction, **kwargs)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
            failure = e
            continue
        if (np.linalg.norm(trial.y-origin.y) <= step/min_cos and
                trial.tangent@direction >= min_cos):
            return trial
    raise ArithmeticError("No local continuation step") from failure


def extremum(problem, before, after, *, tol=3.e-10):
    """Locate zero of the tangent component of the final parameter in a bracket."""
    direction = unit(after.y-before.y)
    if (min(direction@before.tangent, direction@after.tangent) < .6
            or before.tangent[-1]*after.tangent[-1] >= 0):
        raise ValueError("No regular bracket for a turning point")
    memo = {}

    def tangent(u):
        if u not in memo:
            guess = (1-u)*before.y+u*after.y
            point = intersect(problem, guess, direction, tol=tol)
            if point.tangent@direction < .55:
                raise ArithmeticError("Wrong transverse plane")
            memo[u] = point
        return memo[u].tangent[-1]

    t = brentq(tangent, 0., 1., xtol=5.e-11)
    if abs(tangent(t)) > 1.e-8:
        raise ArithmeticError("Zero of the tangent not resolved")
    return memo[t]


def fold_diagnostics(problem, point, *, scale=1., h=.02):
    """Test the two nondegeneracy coefficients of a simple fold numerically.

    Last coordinate is scale * parameter. Return signed coefficients using
    the left singular vector with a positive parameter derivative.
    """
    if h <= 0 or scale <= 0:
        raise ValueError("Positive scale and distance required")
    y = point.y
    middle = problem(y)
    jac = middle.matrix()
    u, s, vh = svd(jac[:, :-1], full_matrices=False)
    if len(s) < 2:
        raise ValueError("Need at least two state variables")
    v, w = vh[-1], u[:, -1]
    v = v if v@point.tangent[:-1] >= 0 else -v
    trans = scale*(w@jac[:, -1])
    if trans < 0:
        trans, w = -trans, -w

    def quadratic(delta):
        d = np.r_[delta*v, 0.]
        return (w@(problem(y+d).r+problem(y-d).r-2*middle.r))/delta**2

    q, q2 = quadratic(h), quadratic(.5*h)
    curve = -q2/trans if trans else None
    return dict(smallest=float(s[-1]), next_sv=float(s[-2]), largest=float(s[0]),
                alignment=float(v@point.tangent[:-1]), transversality=float(trans),
                quadratic=float(q), quadratic_half=float(q2), curvature=curve), v, w
