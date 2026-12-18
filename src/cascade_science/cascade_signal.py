"""Observable changes on energy-by-filling maps, without any integer-filling labels."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Features:
    area: np.ndarray
    centroid: np.ndarray
    width: np.ndarray
    central: np.ndarray
    imbalance: np.ndarray
    cdf: np.ndarray
    transport: np.ndarray
    excess: np.ndarray
    dip: np.ndarray
    dw: float


def _quantile(q, cdf, w):
    i = np.sum(cdf < q, axis=-1)
    hi = np.take_along_axis(cdf, i[..., None], axis=-1)[..., 0]
    prev = np.take_along_axis(cdf, np.maximum(0, i-1)[..., None], axis=-1)[..., 0]
    lo = np.where(i == 0, 0., prev)
    return w[i]+(w[1]-w[0])*(q-lo)/(hi-lo)


def describe(w, signals, *, width=36., center=2.):
    """Integrate each bin by trapezoids; transport treats its mass at the bin center.

    Axes (..., filling, energy), step in filling 0.1. Absent rows are NaNs.
    Width uses uniform density within a bin for sub-pixel quantile interpolation.
    """
    w = np.asarray(w, float)
    s = np.asarray(signals, float)
    if (w.ndim != 1 or len(w) < 9 or s.ndim < 2 or s.shape[-2] < 6 or
            s.shape[-1] != len(w) or not 0 < center < width or np.any(np.diff(w) <= 0) or
            not np.allclose(np.diff(w), w[1]-w[0], atol=1.e-11, rtol=0) or
            not all(x in w for x in (-width, -center, 0., center, width))):
        raise ValueError("Use a uniform, aligned energy grid and the full window")
    keep = abs(w) <= width
    dw = float(w[1]-w[0])
    w, s = w[keep], s[..., keep]
    absent = np.isnan(s).all(axis=-1)
    if np.any(~np.isfinite(s[~absent])) or np.any(s < -1.e-10):
        raise ValueError("Partially missing or negative profile")
    s = np.maximum(s, 0.)
    mass = (s[..., 1:]+s[..., :-1])*(dw/2)
    area = mass.sum(axis=-1)
    if np.any(area <= 0):
        raise ValueError("Nonpositive spectral weight")
    mass /= area[..., None]
    mid = .5*(w[:-1]+w[1:])
    cdf = np.cumsum(mass, axis=-1)
    span = _quantile(.9, cdf, w)-_quantile(.1, cdf, w)
    centroid = mass@mid
    z = mass[..., abs(mid) < center].sum(axis=-1)
    imbalance = mass@np.sign(mid)
    cdf = cdf[..., :-1]
    g = np.diff(cdf, axis=-2)
    transport = dw*np.sum(abs(g), axis=-1)
    # Compare a single step with the prediction of the two neighboring slopes.
    change = g[..., 1:-1, :]-.5*(g[..., :-2, :]+g[..., 2:, :])
    excess = np.full_like(transport, np.nan)
    excess[..., 1:-1] = np.minimum(transport[..., 1:-1], dw*np.sum(abs(change), axis=-1))
    dip = np.full_like(z, np.nan)
    dip[..., 2:-2] = np.minimum(z[..., 4:], z[..., :-4])-z[..., 2:-2]
    return Features(area, centroid, span, z, imbalance, cdf, transport, excess, dip, dw)


def events(f, ok, kind, cutoff):
    """True marks are defined only on fully observed, equally verified supports."""
    if not np.isfinite(cutoff) or cutoff < 0 or np.shape(ok) != f.area.shape:
        raise ValueError("Invalid threshold or filling mask")
    available = np.asarray(ok, bool) & np.isfinite(f.area)
    if kind == "edge":
        span = np.lib.stride_tricks.sliding_window_view(available, 6, axis=-1).all(axis=-1)
        good = np.pad(span, [(0, 0)]*(span.ndim-1)+[(2, 2)])
        v = f.excess
        flag = (v > np.roll(v, 1, axis=-1)) & (v >= np.roll(v, -1, axis=-1)) & (v > cutoff)
    elif kind == "center":
        span = np.lib.stride_tricks.sliding_window_view(available, 5, axis=-1).all(axis=-1)
        good = np.pad(span, [(0, 0)]*(span.ndim-1)+[(2, 2)])
        z = f.central
        flag = (z < np.roll(z, 1, axis=-1)) & (z <= np.roll(z, -1, axis=-1)) & (f.dip >= cutoff)
    else:
        raise ValueError("Unknown event definition")
    return flag & good, good


def match(a, b, tolerance=1):
    """Maximum number of ordered one-to-one matches; minimize total shift next."""
    if (type(tolerance) is not int or tolerance < 0 or
            not all(x < y for v in (a, b) for x, y in zip(v[:-1], v[1:], strict=True))):
        raise ValueError("Use strictly increasing event positions")

    @lru_cache(maxsize=None)
    def best(i, j):
        if i == len(a) or j == len(b):
            return ()
        options = [best(i+1, j), best(i, j+1)]
        if abs(a[i]-b[j]) <= tolerance:
            options.append(((int(a[i]), int(b[j])),)+best(i+1, j+1))
        return min(options, key=lambda v: (-len(v), sum(abs(x-y) for x, y in v), v))
    return best(0, 0)


def compare(f, other):
    """Positive energy shifts in meV and dimensionless amplitude differences."""
    if f.dw != other.dw or f.cdf.shape != other.cdf.shape:
        raise ValueError("Profiles must be on identical grids")
    return dict(transport=np.sum(abs(f.cdf-other.cdf), axis=-1)*f.dw,
                width=abs(f.width-other.width),
                centroid=abs(f.centroid-other.centroid),
                central=abs(f.central-other.central),
                imbalance=abs(f.imbalance-other.imbalance),
                relative_area=2*abs(f.area-other.area)/(f.area+other.area))


def edges(parameters):
    """Undirected nearest parameter neighbors on each slice of the irregular grid."""
    p = np.asarray(parameters, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(np.unique(p, axis=0)) != len(p) or not np.isfinite(p).all():
        raise ValueError("Expected distinct triples")
    pairs = {}
    for j, label in enumerate(("theta", "eps", "w0w1")):
        fixed = [k for k in range(3) if k != j]
        groups = {}
        for i, row in enumerate(p):
            groups.setdefault(tuple(row[fixed]), []).append(i)
        for group in groups.values():
            order = sorted(group, key=lambda i: p[i, j])
            for a, b in zip(order[:-1], order[1:], strict=True):
                step = round(p[b, j]-p[a, j], 7)
                pairs.setdefault((label, step), []).append((a, b))
    return pairs
