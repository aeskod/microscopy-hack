"""Linear witnesses for parameter exclusion with unknown channel weights and bounded observations."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
import warnings


@dataclass
class Comparison:
    """Rows are competitors. Features are grouped by channel, then gate."""
    gap: np.ndarray
    response: np.ndarray

    def dual(self, mixture):
        """A lower bound simultaneous in the weights and all measurements in the box."""
        p = np.asarray(mixture, float)
        if not np.isfinite(p).all() or p.shape != (len(self.gap),) or np.min(p) < 0 or not p.sum():
            raise ValueError("Expected nonnegative counterexample weights")
        p = p/p.sum()
        return p@self.gap-np.abs(np.einsum("i,ijk->jk", p, self.response)).sum(axis=1)

    def optimize(self):
        """Minimize the worst loss difference. Variables are w, w*position and epigraph."""
        n, channels, count = self.response.shape
        main = np.c_[self.gap, self.response.reshape(n, -1), -np.ones(n)]
        k = channels*count
        select = -np.repeat(np.eye(channels), count, axis=0)
        bounds = np.c_[select, np.eye(k), np.zeros(k)]
        mirror = np.c_[select, -np.eye(k), np.zeros(k)]
        block = np.vstack([main, bounds, mirror])
        total = np.r_[np.ones(channels), np.zeros(k+1)]
        obj = np.zeros_like(total)
        obj[-1] = 1
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options.*threads", category=OptimizeWarning)
            fit = linprog(obj, A_ub=block, b_ub=np.zeros(len(block)), A_eq=total[None], b_eq=[1.],
                      bounds=[(0., None)]*channels+[(None, None)]*(k+1), method="highs",
                      options={"threads": 1, "primal_feasibility_tolerance": 1.e-9, "dual_feasibility_tolerance": 1.e-9})
        if not fit.success:
            raise ArithmeticError(fit.message)
        w = np.maximum(fit.x[:channels], 0.)
        position = fit.x[channels:-1].reshape(channels, count)
        position = np.divide(position, w[:, None], out=np.zeros_like(position), where=w[:, None] > 0.)
        mixture = np.maximum(-fit.ineqlin.marginals[:n], 0.)
        return w/w.sum(), np.clip(position, -1., 1.).T, mixture/mixture.sum()


def design(candidate, others, center, radius, projection):
    """Loss(a)-Loss(b) for a diagonal metric is affine in w and the weighted observations."""
    a, b, c, d, p = [np.asarray(u, float) for u in (candidate, others, center, radius, projection)]
    if (a.ndim != 2 or b.ndim != 3 or b.shape[1:] != a.shape or a.shape != c.shape or c.shape != d.shape
            or not a.size or not b.size or np.any(d < 0) or p.shape != (a.shape[1], len(a), len(a))
            or not all(np.all(np.isfinite(q)) for q in (a, b, c, d, p))):
        raise ValueError("Incompatible paths or invalid error box")
    pa = np.einsum("kij,jk->ki", p, a-c)
    pb = np.einsum("kij,vjk->vki", p, b-c)
    gap = np.mean((pa-pb)*(pa+pb), axis=-1)
    response = (-2/len(a))*np.einsum("kij,vki->vkj", p, pa-pb)*d.T
    return Comparison(gap, response)


def direct(candidate, others, point, weights, projection):
    """Re-evaluate by direct squared norms, without the LP transformation."""
    def costs(paths):
        subtotal = 0.
        for j, w in enumerate(weights):
            filtered = (paths[..., j]-point[:, j]) @ projection[j].T
            subtotal = subtotal+w*np.mean(filtered**2, axis=-1)
        return subtotal
    return costs(candidate)-costs(others)


def verify(candidate, others, center, radius, projection):
    check = design(candidate, others, center, radius, projection)
    w, position, mix = check.optimize()
    y = center+radius*position
    primal = float(np.max(direct(candidate, others, y, w, projection)))
    dual = check.dual(mix)
    if not (np.isfinite(dual).all() and np.isfinite(primal)
            and abs(primal-float(dual.min())) <= 5.e-7*max(1., abs(primal))):
        raise ArithmeticError("Primal and independently computed dual bounds disagree")
    return w, y, mix, primal, dual
