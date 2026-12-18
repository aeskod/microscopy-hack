"""Separate common and differential motion of two remote spectroscopic thresholds."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class Threshold:
    position: np.ndarray
    score: np.ndarray
    snr: np.ndarray
    edge: np.ndarray
    confidence: np.ndarray


def slope_kernel(n, step):
    """Linear filter for right minus left fitted slopes, including the center in both."""
    if n < 2 or step <= 0:
        raise ValueError("Invalid half window")
    t = np.arange(n+1)-n/2
    return -np.r_[t[:-1], n, t[-2::-1]]/(step*(t@t))


def affine_free(x):
    x = np.asarray(x, float)
    t = np.arange(x.shape[-1])-.5*(x.shape[-1]-1)
    return x-x.mean(axis=-1, keepdims=True)-((x@t)/(t@t))[..., None]*t


def score_map(energy, y, direction, method, width):
    """Each gate is analyzed separately. Both methods remove an arbitrary linear background."""
    e, y = np.asarray(energy), np.asarray(y, float)
    dw = np.median(np.diff(e))
    if (y.ndim != 2 or len(e) != y.shape[1] or not np.all(np.isfinite(y)) or
            not np.allclose(np.diff(e), dw, atol=5.e-5) or dw <= 0 or direction not in (-1, 1)):
        raise ValueError("Expected a complete uniformly sampled map")
    noise = np.median(np.abs(np.diff(y, n=2, axis=1)), axis=1)/(.67448975*np.sqrt(6.))
    if method == "slope":
        n = round(width/dw)
        k = slope_kernel(n, dw)
        correction = 0.
    elif method == "profile":
        if width <= 0:
            raise ValueError("Nonpositive edge scale")
        n = round(11./dw)
        z = expit(direction*np.arange(-n, n+1)*dw/width)
        k = affine_free(z)
        k /= np.linalg.norm(k)
        # Report the near-side maximum of the second derivative, not the inflection.
        correction = direction*width*np.arccosh(2.)
    else:
        raise ValueError(method)
    view = np.lib.stride_tricks.sliding_window_view(y, 2*n+1, axis=1)
    raw = np.einsum("ijk,k->ij", view, k)
    if method == "profile":
        # Free gain plus line. Use matched-filter significance and goodness of shape.
        resid = affine_free(view)
        norm = np.maximum(np.sqrt(np.sum(resid**2, axis=-1)), 1.e-12)
        shape = np.clip(raw/norm, 0., 1.)
    else:
        shape = np.ones_like(raw)
    snr = raw/(np.maximum(noise[:, None], 1.e-8)*np.linalg.norm(k))
    return e[n:-n]-correction, raw, snr, shape


def trace(axis, scores, penalty):
    """Track an edge with quadratic step cost. Set penalty to 0 for independent labels."""
    if penalty < 0 or not np.isfinite(scores.max(1)).all():
        raise ValueError("Empty band or invalid step cost")
    if not penalty:
        return scores.argmax(1)
    d = penalty*(axis[:, None]-axis[None, :])**2
    d[d > penalty*7.**2] = np.inf
    parent = np.zeros(scores.shape, int)
    best = scores[0]
    for i in range(1, len(scores)):
        before = best[:, None]-d
        parent[i] = np.argmax(before, axis=0)
        best = scores[i]+np.max(before, axis=0)
    if not np.isfinite(best.max()):
        raise ValueError("No continuous threshold")
    idx = np.empty(len(scores), int)
    idx[-1] = best.argmax()
    for i in range(len(idx)-2, -1, -1):
        idx[i] = parent[i+1, idx[i+1]]
    return idx


def extract(x, e, y, direction, method, width, corridor=16., penalty=0., offset=0.):
    """Use a broad search interval chosen on the images, not the theoretical curves."""
    xx = np.asarray(x)
    t, raw, snr, shape = score_map(e, y, direction, method, width)
    if xx.shape != raw.shape[:1] or not np.isfinite(xx).all():
        raise ValueError("Wrong gate vector")
    center = (59.-7.5*xx if direction == 1 else -49.-7.*xx)+offset
    legal = (abs(t[None]-center[:, None]) <= corridor) & (direction*t[None] > 20.)
    focus = np.flatnonzero(legal.any(0))
    t, raw, snr, shape, legal = (t[focus], raw[:, focus], snr[:, focus],
                                  shape[:, focus], legal[:, focus])
    quality = np.maximum(raw, 0.)*shape
    norm = np.maximum(np.where(legal, quality, 0.).max(1, keepdims=True), 1.e-12)
    score = np.where(legal, quality/norm, -np.inf)
    j = trace(t, score, penalty)
    i = np.arange(len(j))
    inside = (j > 0) & (j < len(t)-1)
    k = np.clip(j, 1, len(t)-2)
    a, b, c = (quality[i, k+off] for off in [-1, 0, 1])
    curvature = 2*b-a-c
    shift = np.divide((c-a)/2, curvature, out=np.zeros(len(j)), where=curvature > 1.e-10)
    sub = np.where(inside, np.clip(shift, -.5, .5), 0.)
    location = t[j]+sub*np.median(np.diff(t))
    edge = ~inside | ~legal[i, k-1] | ~legal[i, k+1]
    reliable = (~edge & (snr[i, j] >= 3.) & (shape[i, j] >= .55) & (score[i, j] >= .3))
    return Threshold(location, raw[i, j], snr[i, j], edge, reliable)


def smooth(gate, data, mask, span):
    """Symmetric boxcar. Partial windows require the center and two thirds of neighbors."""
    separation = abs(gate[:, None]-gate[None, :])
    visible = separation <= .5*span+1.e-9
    weight = visible & mask[None]
    counts = weight.sum(1)
    ok = mask & (3*counts >= 2*visible.sum(1))
    result = weight@np.where(mask, data, 0.)/np.maximum(counts, 1)
    return np.where(ok, result, np.nan)


def design(x, method):
    order = int(method != "constant")
    block = [np.ones_like(x)]
    if order:
        block.append(x)
    if method == "harmonic":
        block.extend((np.sin(2*np.pi*x), np.cos(2*np.pi*x)))
    return np.column_stack(block)


def centered(x, z, method="linear"):
    mat = design(x, method)
    ok = np.isfinite(z)
    if ok.sum() < len(mat[0])+1:
        return z*np.nan
    return z-mat@np.linalg.lstsq(mat[ok], z[ok], rcond=None)[0]


def curvature(x, y, at, h, gap=.13):
    """Three-point contrast, rejecting interpolation through unresolved holes."""
    keep = np.isfinite(y)
    tt = np.asarray(x)[keep]
    where = np.array([at-h, at, at+h])
    if not len(tt) or tt[0] > where[0] or tt[-1] < where[-1]:
        return np.nan
    j = np.minimum(np.searchsorted(tt, where), len(tt)-1)
    i = np.maximum(j-1, 0)
    if np.any((tt[j]-tt[i] > gap) & (abs(tt[j]-where) > 1.e-9)):
        return np.nan
    return np.interp(where, tt, y[keep])@np.array([-.5, 1., -.5])


def block_predictions(x, target, proxies, *, cap=3.6, chunk=.6, guard=.31, independent=True):
    """Hold out contiguous blocks. Competing estimates must use the same train and test points."""
    keep = np.isfinite(target) & (abs(x) <= cap)
    for y in proxies.values():
        keep &= np.isfinite(y)
    for block in np.arange(-int(np.ceil(cap/chunk)), int(np.ceil(cap/chunk))):
        start, end = round(chunk*block, 8), round(chunk*(block+1), 8)
        test = (x >= start-1.e-9) & (x < end-1.e-9) & keep
        train = ((x < start-guard-1.e-9) | (x >= end+guard-1.e-9)) & keep
        if independent:
            train &= x*float(np.sign(end+start)) > 1.e-9
        if train.sum() < 5 or test.sum() < 2:
            continue
        for method in ("constant", "linear", "interpolate", "harmonic", *proxies):
            proxy = proxies[method] if method in proxies else np.zeros_like(x)
            residual = target-proxy
            if method == "interpolate":
                prediction = np.interp(x, x[train], residual[train])
            else:
                basis = design(x, "constant" if method.endswith("_constant") else method)
                fit = np.linalg.lstsq(basis[train], residual[train], rcond=None)[0]
                prediction = proxy+basis@fit
            error = prediction-target
            pairs = test[1:] & test[:-1]
            yield dict(method=method, block=int(block), train=int(train.sum()), n=int(test.sum()),
                       pairs=int(pairs.sum()), squared=float(error[test]@error[test]),
                       increments=float(np.sum(np.diff(error)[pairs]**2)),
                       max_error=float(abs(error[test]).max()))
