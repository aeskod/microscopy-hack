"""Spectral fits with explicit transfer, finite supports and no test-row calibration."""
from dataclasses import dataclass

import numpy as np

from .periodic_spectra import basis, predictor


@dataclass(frozen=True)
class Comparison:
    predicted: np.ndarray
    error: np.ndarray
    gain: np.ndarray


METHODS = ("shape", "difference", "static", "trend", "gain0", "gain2")


def estimate(x, y, candidates, train, method):
    """Every model uses the same observed rows. 'difference' omits edges over holes."""
    z, y, tr = np.asarray(candidates, float), np.asarray(y, float), np.asarray(train, int)
    if (z.ndim != 3 or z.shape[1:] != y.shape or y.shape[0] != len(x) or
            tr.ndim != 1 or not len(tr) or tr[0] < 0 or tr[-1] >= len(x) or
            not np.all(np.diff(tr) > 0) or not np.isfinite(y[tr]).all() or
            not np.isfinite(z[:, tr]).all() or method not in METHODS):
        raise ValueError("Bad model or partition")
    gain = np.ones(len(z))
    if method in ("shape", "difference"):
        prediction = z
    else:
        order = 2 if method in ("trend", "gain2") else 0
        op = predictor(basis(x, order), tr)
        signal = op@y[tr]
        q = z-op@z[:, tr]
        if method.startswith("gain"):
            a, b = q[:, tr], y[tr]-signal[tr]
            power = np.einsum("mxe,mxe->m", a, a)
            match = np.einsum("mxe,xe->m", a, b)
            gain.fill(0.)
            np.divide(np.maximum(match, 0.), power, out=gain, where=power > 1.e-18)
        prediction = signal+gain[:, None, None]*q
    residual = prediction[:, tr]-y[tr]
    if method == "difference":
        ok = (np.diff(tr) == 1) & np.isclose(np.diff(x[tr]), .1, atol=1.e-10, rtol=0.)
        if not ok.any():
            raise ValueError("No contiguous training increments")
        residual = np.diff(residual, axis=1)[:, ok]
    return Comparison(prediction, np.sum(residual**2, axis=(1, 2))/residual.shape[1], gain)


def common(x, y, z, valid, pair, first, other, method):
    """Recheck two candidates on identical points after primary selection."""
    idx = np.array([first, other], dtype=int)
    for mask, keep in [("verified", valid), ("pair", valid & pair)]:
        tr = np.flatnonzero(np.all(keep[idx], axis=0))
        n, m = len(tr), int((np.diff(tr) == 1).sum())
        if n < 6 or (method == "difference" and not m):
            yield dict(mask=mask, rows=n, pairs=m, first=None, other=None, delta=None)
            continue
        a, b = estimate(x, y, z[idx], tr, method).error
        yield dict(mask=mask, rows=n, pairs=m, first=a, other=b, delta=b-a)


def pool(errors):
    """An equal number of registered rows per experiment is assumed."""
    z = np.stack(errors)
    if z.ndim != 2 or np.any(z < 0) or not np.isfinite(z).all():
        raise ValueError("Need a finite vector of nonnegative losses for each scan")
    return np.mean(z, axis=0)
