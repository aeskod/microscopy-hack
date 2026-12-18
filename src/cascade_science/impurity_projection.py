"""Positive self-energy projection with two independent equal-time measurements.

Use only imaginary-axis quantities. The poles are a numerical basis, and are
not suitable for interpreting a real-axis spectrum. This method is iterative.
A returned fit can miss the targets: inspect the residuals before accepting it.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from .ipt_reference import moment, pair_min


@dataclass(frozen=True)
class Fit:
    sigma: np.ndarray
    green: np.ndarray
    occupation_error: float
    pair_error: float
    rms: float
    accepted: bool


def constrained(grid, mu_f, u, delta, green, n, pair, *, stride=1, support=500., spacing=1.):
    """Fit Dyson's equation and the measured charge and interaction trace.

    Each step solves a nonnegative least-squares problem for the linearized
    constraints. A backtracking search requires descent in the nonlinear loss.
    """
    z, green, delta = grid.z, np.asarray(green), np.asarray(delta)
    if (not 0 < n < 1 or u <= 0 or pair < pair_min(n)-1.e-10 or pair > n*n+1.e-10 or
            not np.isfinite([mu_f, n, pair, u, spacing, support]).all() or
            delta.shape != z.shape or green.ndim != 1 or not 0 < len(green) <= len(z) or
            not np.isfinite(green).all() or not np.isfinite(delta).all() or stride < 1 or
            support < 100 or spacing <= 0):
        raise ValueError("Invalid positive impurity model or observation")
    level = mu_f-7*u*(n-.5)
    mass = moment(n, pair, u)
    inv = z+level-delta
    pos = np.r_[np.arange(spacing, 60., spacing), np.geomspace(60., support, 45)]
    poles = np.r_[-pos[::-1], 0., pos]
    kernel = mass/(z[:, None]-poles)
    fit = slice(0, len(green), stride)
    scale = 1/np.maximum(abs(inv[fit]), 1.)
    m = kernel[fit] * (green[fit]*scale)[:, None]
    rhs = (green[fit]*inv[fit]-1)*scale
    design = np.vstack((m.real, m.imag, np.ones(len(poles))))
    target = np.r_[rhs.real, rhs.imag, 1.]

    def evaluate(coeff):
        live = coeff > 0
        sigma = kernel[:, live] @ coeff[live]
        g = 1/(inv-sigma)
        err = np.array([grid.occ(g)-n, grid.trace(sigma*g)/(7*u) - (pair-n*n)])
        diff = design @ coeff-target
        return sigma, g, err, diff @ diff

    c, _ = nnls(design, target, maxiter=4000)
    c /= c.sum()
    s, g, err, loss = evaluate(c)
    # The two residuals are dimensionless. Continuation helps avoid jumps
    # between unrelated local minima when the initial projection is biased.
    for weight in (.5, 10., 100.):
        for _ in range(5):
            dg = grid.weights*g**2
            dt = grid.weights*(1+s*g)*g/(7*u)
            jac = np.array([(dg @ kernel).real, (dt @ kernel).real])
            mat = np.vstack([design, weight*jac, np.full(len(c), max(1., weight))])
            b = np.r_[target, weight*(jac @ c-err), max(1., weight)]
            trial, _ = nnls(mat, b, maxiter=4000)
            trial /= trial.sum()
            for scale_step in (1., .5, .25, .125, .0625):
                proposed = (1-scale_step)*c+scale_step*trial
                sh, gh, eh, obj = evaluate(proposed)
                if obj+weight**2*(eh @ eh) < loss+weight**2*(err @ err)-1.e-17:
                    c, s, g, err, loss = proposed, sh, gh, eh, obj
                    break
            else:
                break
    rms = float(np.sqrt(np.mean(abs(g[fit]-green[fit])**2)))
    return Fit(s, g, err[0], err[1], rms, bool(np.max(abs(err)) < 5.e-5))
