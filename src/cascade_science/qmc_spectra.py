"""Local spectral tables. Keep the native grid and distinguish nominal and integral charge."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

KB = .08617333262  # meV/K
TEMPERATURE = {1: 5.8, 2: 11.6, 3: 11.6, 5: 5.8, 6: 46.4}


def combine(x, y):
    """Sort and average duplicate rows, retaining the largest absolute discrepancy."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (y.ndim != 2 or x.shape != y.shape[:1] or len(x) < 2 or not np.isfinite(x).all()
            or not np.isfinite(y).all()):
        raise ValueError("Need finite axes and a two-dimensional array")
    order = np.argsort(x, kind="stable")
    u, at, count = np.unique(x[order], return_index=True, return_counts=True)
    if len(u) < 2:
        raise ValueError("No variation on axis")
    z = np.add.reduceat(y[order], at, axis=0)/count[:, None]
    spread = max((float(np.max(np.ptp(y[order[i:i+n]], axis=0)))
                  for i, n in zip(at, count, strict=True) if n > 1), default=0.)
    return u, z, spread


def linear_grid(x, query):
    """Interpolation matrix and width of every bracket, zero for a measured abscissa."""
    x, q = np.asarray(x, float), np.asarray(query, float)
    if (x.ndim != 1 or len(x) < 2 or not np.all(np.diff(x) > 0) or not np.isfinite(x).all()
            or q.ndim != 1 or not len(q) or not np.isfinite(q).all()
            or q.min() < x[0]-1.e-12 or q.max() > x[-1]+1.e-12):
        raise ValueError("Interpolation outside support or bad grid")
    b = np.clip(np.searchsorted(x, q), 1, len(x)-1)
    d = x[b]-x[b-1]
    t = np.clip((q-x[b-1])/d, 0., 1.)
    row = np.arange(len(q))
    mat = np.zeros((len(q), len(x)))
    mat[row, b-1] = 1.-t
    mat[row, b] = t
    return mat, np.where(np.minimum(t, 1.-t)*d < 1.e-12, 0., d)


def energy_matrix(w, energy, shifts, mass):
    """Map point samples of a PL spectrum into measured values at target energies."""
    w, e, z, k = (np.asarray(x, float) for x in (w, energy, shifts, mass))
    if (any(a.ndim != 1 or not len(a) or not np.isfinite(a).all() for a in (w, e, z, k))
            or len(w) < 2 or not np.all(np.diff(w) > 0) or z.shape != k.shape
            or k.min() < 0 or abs(k.sum()-1.) > 1.e-12 or abs(k@z) > 1.e-12):
        raise ValueError("Invalid mesh or uncentered response")
    x = e[:, None]+z
    if x.min() < w[0] or x.max() > w[-1]:
        raise ValueError("Insufficient energy span")
    i = np.clip(np.searchsorted(w, x), 1, len(w)-1)
    r = (x-w[i-1])/(w[i]-w[i-1])
    op = np.zeros((len(e), len(w)))
    j = np.arange(len(e))[:, None]
    np.add.at(op, (j, i), k*r)
    np.add.at(op, (j, i-1), k*(1-r))
    if max(abs(op.sum(axis=1)-1)) > 1.e-12 or max(abs(op@w-e)) > 1.e-10:
        raise ArithmeticError("Failed affine reproduction")
    return op


@dataclass(frozen=True)
class Local:
    group: int
    x: np.ndarray
    w: np.ndarray
    spectra: np.ndarray
    diagnostics: dict

    def measure(self, e, z, k):
        return self.spectra@energy_matrix(self.w, e, z, k).T

    def sample(self, measured, filling, *, integral=False, side=1):
        """Hole spectra are evaluated at (-x, -E). The energy grid must be symmetric."""
        if side not in (-1, 1) or self.group == 1 and integral:
            raise ValueError("Unknown side or no charge calibration")
        use = self.x <= 0 if self.group == 5 else np.ones(len(self.x), bool)
        orientation = -1 if self.group == 5 else side
        axis = self.integrals()[2] if integral else self.x
        x, y, _ = combine(orientation*axis[use], measured[use, ::orientation])
        m, gaps = linear_grid(x, filling)
        return m@y, gaps

    def integrals(self):
        t = KB*TEMPERATURE[self.group]
        mass = np.trapezoid(self.spectra, self.w)
        occ = np.trapezoid(self.spectra*expit(-self.w/t), self.w)
        n = None if self.group == 1 else 24*occ/mass-12
        return mass, occ, n


def read_local(root, group):
    if group not in TEMPERATURE:
        raise ValueError("Select a local filling map, excluding fixed momentum and T scans")
    path = root/f"cascade_plot_{group}"
    if group == 1:
        x, w, a = [np.loadtxt(path/(name+".dat")) for name in ("nu", "w", "cascades_full")]
    else:
        filename = {5: "A_tot.csv", 6: "Aw_tot.dat"}.get(group, "aw_tot.dat")
        c, w, a = np.loadtxt(path/filename, skiprows=int(group == 5),
                             delimiter="," if group == 5 else None).T
        starts = np.flatnonzero(np.r_[True, np.diff(c) != 0])
        if np.ptp(np.diff(np.r_[starts, len(c)])):
            raise ValueError("Ragged spectra")
        x = c[starts]-(0. if group == 5 else 12.)
        a = a.reshape(len(x), -1)
        w = w.reshape(a.shape)
        if not np.array_equal(w, np.broadcast_to(w[0], w.shape)):
            raise ValueError("Energy mesh varies with filling")
        w = w[0]
    if (a.shape != (len(x), len(w)) or a.min() < 0 or (a.max(axis=1) <= 0).any()
            or np.min(np.diff(w)) < 0):
        raise ValueError("Check axes and spectral sign")
    info = dict(raw_rows=len(x), raw_columns=len(w), reverse=int((np.diff(x) < 0).sum()))
    w, y, dw = combine(w, a.T)
    x, a, dx = combine(x, y.T)
    info.update(energy_spread=dw, filling_spread=dx,
                largest_gap=float(np.max(np.diff(x))), largest_dw=float(np.max(np.diff(w))))
    return Local(group, x, w, a, info)


def double_center(values):
    """Remove a free energy profile. Input is row-centered in the chosen energy metric."""
    return values-np.mean(values, axis=-2, keepdims=True)


def contrast_stats(measured, model):
    """Regression through zero after both centering operations. Keep the signed slope."""
    y, x = (double_center(a) for a in (measured, model))
    if y.ndim != 2 or x.shape != y.shape or not np.isfinite([y, x]).all():
        raise ValueError("Check contrast shapes and finiteness")
    yy, xx, xy = np.sum(y*y), np.sum(x*x), np.sum(x*y)
    def size(v):
        return float(np.linalg.norm(v)/np.sqrt(len(v)))
    return dict(observed=size(y), model=size(x), error=size(y-x),
                correlation=float(xy/np.sqrt(xx*yy)) if min(xx, yy) > 1.e-18 else None,
                slope=float(xy/xx) if xx > 1.e-18 else None,
                diff_observed=size(np.diff(y, axis=0)), diff_model=size(np.diff(x, axis=0)),
                diff_error=size(np.diff(y-x, axis=0)))
