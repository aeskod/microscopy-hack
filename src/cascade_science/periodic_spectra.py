"""Registered tests of repeated spectral features against smooth and periodic forecasts."""
from dataclasses import dataclass

import numpy as np


def normalized(values, energy, *, background=None):
    """Mean-one spectra times square-root trapezoid weights, for Euclidean scoring."""
    energy = np.asarray(energy, float)
    data = np.asarray(values, float)
    if (energy.ndim != 1 or len(energy) < 2 or energy[0] >= energy[-1] or
            not np.allclose(np.diff(energy), energy[1]-energy[0], atol=1.e-10, rtol=0) or
            data.shape[-1:] != energy.shape or not np.all(np.isfinite(data))):
        raise ValueError("Use a finite map and a uniform, increasing energy grid")
    if background is not None:
        if not 0 <= background < 1:
            raise ValueError("Check background fraction")
        data = np.maximum(0., data-np.quantile(data, background, axis=-1, keepdims=True))
    weights = np.ones_like(energy)
    weights[[0, -1]] = .5
    weights /= weights.sum()
    mean = data@weights
    if np.any(mean <= 0):
        raise ValueError("Non-positive signal integral")
    return data*(np.sqrt(weights)/mean[..., None])


def blocks(size, *, count=6, buffer=2):
    """Fixed width test blocks. Neighbors of the test block are never in training."""
    if size % count or size < 2*count or buffer < 0:
        raise ValueError("Incompatible folds")
    k = np.arange(size)
    for test in np.split(k, count):
        train = k[(k < test[0]-buffer) | (k > test[-1]+buffer)]
        if len(train) < 5:
            raise ValueError("Training set too small")
        yield train, test


def basis(nu, order=2, harmonic=False):
    x = np.asarray(nu, float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or not np.all(np.diff(x) > 0):
        raise ValueError("Check fillings")
    design = np.vander((x-x.mean())/np.ptp(x), order+1, increasing=True)
    if harmonic:
        design = np.c_[design, np.cos(2*np.pi*x), np.sin(2*np.pi*x)]
    return design


def predictor(design, train):
    use = design[train]
    if len(np.unique(train)) != len(train) or np.linalg.matrix_rank(use) != use.shape[1]:
        raise ValueError("Check training rows, design has to have full rank")
    return design@np.linalg.pinv(use)


def coefficients(values, nu):
    """Cosine and sine conditioned on a quadratic background, at each energy."""
    design = basis(nu, harmonic=True)
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Harmonic is aliased by the sampling design")
    return np.linalg.pinv(design)[-2:]@values


def harmonic_match(target, model):
    """No shift in scoring. A positive diagnostic shift means the data crest occurs later."""
    y, x = (np.asarray(z, float) for z in [target, model])
    if y.shape != x.shape or y.ndim != 2 or y.shape[0] != 2 or not np.isfinite([x, y]).all():
        raise ValueError("Expected two pairs of harmonic coefficients")
    ay, ax = np.linalg.norm(y), np.linalg.norm(x)
    if ay <= 1.e-12:
        raise ValueError("No measurable target harmonic")
    cross = np.vdot(x[0]+1j*x[1], y[0]+1j*y[1])
    angle = None if abs(cross) < ay*1.e-12 else float(np.angle(cross)/(2*np.pi))
    norm = ay*ax
    return dict(data_amplitude=ay, amplitude=ax, phase_lag=angle,
                cosine=float(cross.real/norm) if ax > 1.e-12 else 0.,
                rotated=float(abs(cross)/norm) if ax > 1.e-12 else 0.,
                explained=1.-np.sum((x-y)**2)/ay**2)


def baselines(nu, target, train):
    """All depend only on the training rows of the target, including edge extrapolation."""
    result = {}
    for key, order, harmonic in (("mean", 0, False), ("linear", 1, False),
                                 ("quadratic", 2, False), ("periodic", 2, True)):
        result[key] = predictor(basis(nu, order, harmonic), train)@target[train]
    result["interpolate"] = np.stack([np.interp(nu, nu[train], line)
                                      for line in target[train].T], axis=1)
    return result


@dataclass(frozen=True)
class Family:
    prediction: np.ndarray
    gain: np.ndarray
    score: np.ndarray


def forecasts(nu, target, candidates, train, *, step=.1):
    """Profile an unrestricted quadratic trend per channel and one positive model gain.

    With shape indexed by candidate, filling, energy, the training-only projection
    commutes with subtraction of gain times a candidate (partial regression).
    """
    bank = np.asarray(candidates, float)
    if (bank.ndim != 3 or bank.shape[1:] != target.shape or not np.isfinite(bank).all()
            or not np.isfinite(target[train]).all()):
        raise ValueError("Incompatible model or training data")
    p = predictor(basis(nu), train)
    trend = p@target[train]
    residual = bank-p@bank[:, train]
    xr, yr = residual[:, train], target[train]-trend[train]
    xx = np.einsum("ijk,ijk->i", xr, xr)
    xy = np.einsum("ijk,jk->i", xr, yr)
    gain = np.zeros(len(bank))
    np.divide(np.maximum(xy, 0.), xx, out=gain, where=xx > 1.e-20)
    fitted = trend+gain[:, None, None]*residual
    a = np.sum((bank[:, train]-target[train])**2, axis=(1, 2))
    b = np.sum((fitted[:, train]-target[train])**2, axis=(1, 2))
    c = train[:-1][(np.diff(train) == 1) & np.isclose(np.diff(nu[train]), step)]
    if not len(c):
        raise ValueError("No training increments")
    u = bank[:, c+1]-bank[:, c]
    v = target[c+1]-target[c]
    d = np.sum((u-v)**2, axis=(1, 2))
    return dict(direct=Family(bank, np.ones(len(bank)), a),
                addition=Family(fitted, gain, b),
                steps=Family(bank, np.ones(len(bank)), d))


def losses(y, pred, test, nu, *, step=.1):
    """Accumulated test loss. Increments crossing train, buffer or gap are excluded."""
    ix = np.asarray(test)
    if np.any(np.diff(ix) <= 0):
        raise ValueError("Repeated or unordered test points")
    error = (y-pred)[ix]
    use = (np.diff(ix) == 1) & np.isclose(np.diff(nu[ix]), step)
    change = np.diff(error, axis=0)[use]
    return dict(n=len(ix), pairs=len(change), shape=np.sum(error**2),
                delta=np.sum(change**2), negative=int(np.sum(pred[ix] < 0)))
