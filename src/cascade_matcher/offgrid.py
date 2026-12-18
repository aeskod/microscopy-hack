"""Interpolate independently aligned spectra along edges of the available grid."""

from collections import defaultdict

import numpy as np
from scipy.optimize import nnls

from .benchmark import PARAMETERS
from .channels import aligned_maps


def lines(points):
    """Group named parameter dictionaries by the two fixed coordinates."""
    for axis in PARAMETERS:
        groups = defaultdict(list)
        for name, point in points.items():
            groups[tuple(point[k] for k in PARAMETERS if k != axis)].append(name)
        for group in groups.values():
            yield axis, sorted(group, key=lambda name: points[name][axis])


def _joint(points, templates, observed, center):
    """Project onto the nonnegative cone of the Probe winner and its axis neighbours."""
    local = [center]
    for _, group in lines(points):
        if center in group:
            index = group.index(center)
            local.extend(group[max(0, index - 1):index])
            local.extend(group[index + 1:index + 2])
    design = np.column_stack([templates[name] for name in local])
    weights, _ = nnls(design, observed)
    if weights.sum() == 0:
        weights[0] = 1.
    weights /= weights.sum()
    mixture = {name: float(w) for name, w in zip(local, weights) if w > 0}
    estimate = {k: sum(w * points[name][k] for name, w in mixture.items()) for k in PARAMETERS}
    return estimate, mixture


def interpolate(points, maps):
    """Fit the observation (first map) to positive mixtures of adjacent unit templates.

    Subsequent maps follow the iteration order of points. Return the best endpoint
    if no interior projection increases cosine similarity.
    """
    if not points or len(maps) != len(points) + 1:
        raise ValueError("Expected an observation and one map per grid point")
    flat = np.asarray(maps, dtype=float).reshape(len(maps), -1)
    norms = np.linalg.norm(flat, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Expected finite nonzero spectra")
    vectors = flat / norms[:, None]
    templates = dict(zip(points, vectors[1:], strict=True))
    scores = dict(zip(points, vectors[1:] @ vectors[0], strict=True))
    left = right = max(scores, key=scores.get)
    joint, mixture = _joint(points, templates, vectors[0], next(iter(points)))
    best, weight, axis = float(scores[left]), 0., None
    for key, group in lines(points):
        for a, b in zip(group, group[1:]):
            # Invert the 2x2 Gram matrix up to its common determinant.
            corr = templates[a] @ templates[b]
            if abs(corr) >= 1 - 1e-12:
                continue
            u = scores[a] - corr * scores[b]
            v = scores[b] - corr * scores[a]
            if min(u, v) <= 0:
                continue
            score = np.sqrt((u * scores[a] + v * scores[b]) / (1 - corr**2))
            if score > best + 1e-12:
                left, right, axis = a, b, key
                best, weight = float(score), float(v / (u + v))
    estimate = dict(points[left])
    if axis is not None:
        estimate[axis] += weight * (points[right][axis] - points[left][axis])
    return dict(continuous=estimate, joint=joint, mixture=mixture, left=left, right=right, axis=axis,
                weight=weight, similarity=best)


def predict(matcher, sample):
    """Predict parameters on the Wong low grid from axes and dI/dV only."""
    observed = {k: np.asarray(sample[k], dtype=float) for k in ("bias", "gate", "didv")}
    ranked = matcher.rank(observed, method="probe")
    points = {c.name: {k: getattr(c, k) for k in PARAMETERS} for c in ranked}
    maps = aligned_maps(matcher._physical, observed, ranked, False)
    return dict(discrete=points[ranked[0].name], probe=ranked[0].name,
                **interpolate(points, maps))
