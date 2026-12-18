"""Track local maxima across adjacent spectra on the 1 mV comparison grid."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks


@dataclass(frozen=True)
class Settings:
    prominence: float = 0.05  # fraction of the column range
    radius: int = 5  # maximum ordinary displacement, in mV
    multiscale: bool = False


@dataclass(frozen=True)
class Transition:
    index: int  # left column
    before: int  # sample indices in the bias axis
    after: int
    label: str

    @property
    def candidate(self):
        return abs(self.after - self.before) > 8

    @property
    def uncertain(self):
        return self.label in ("edge", "unresolved", "partial", "break")


def pair_indices(left, right, radius=1):
    """Maximum number of pairs, then minimum total distance. Return values."""
    if not len(left) or not len(right):
        return []
    dist = np.abs(np.subtract.outer(left, right))
    # A forbidden assignment costs more than all feasible distances combined.
    cost = np.where(dist <= radius, dist, radius * min(dist.shape) + 1)
    rows, cols = linear_sum_assignment(cost)
    return [(int(left[i]), int(right[j])) for i, j in zip(rows, cols) if dist[i, j] <= radius]


def _peaks(row, scales, fraction):
    threshold = fraction * np.ptp(row)
    indices = find_peaks(row, distance=3, prominence=threshold if not scales else threshold / 3)[0]
    if not scales:
        return indices.tolist()
    # Keep the original positions and heights. A second scale must support a peak.
    supported = set()
    for signal in scales:
        other = find_peaks(signal, distance=3, prominence=threshold)[0]
        supported.update(i for i, _ in pair_indices(indices, other, 2))
    return sorted(supported)


def _classify(i, a, b, width, peaks, links):
    if min(a, b, width - 1 - a, width - 1 - b) <= 1:
        return "edge"
    if a not in peaks[i] or b not in peaks[i + 1]:
        return "unresolved"
    old_continues = a in links[i]
    new_existed = b in links[i].values()
    if old_continues and new_existed:
        return "exchange"
    if old_continues or new_existed:
        return "partial"
    # The old track ends and another starts. Require support on both flanks,
    # without interpolating over the discontinuity or forcing a long link.
    if i == 0 or i + 1 == len(links):
        return "break"
    if a not in links[i - 1].values() or b not in links[i + 1]:
        return "break"
    return "jump"


def analyze(values, settings=None):
    """Adjudicate changes of the dominant peak. None selects plain argmax.

    peaks and links use bias indices. Unlinked vertices end or start a track.
    No physical identity is implied by a 'jump' label.
    """
    y = np.asarray(values, dtype=float)
    if y.ndim != 2 or min(y.shape) < 2 or not np.isfinite(y).all():
        raise ValueError("Expected a complete finite map [filling, bias]")
    maxima = y.argmax(axis=1).tolist()
    if settings is None:
        peaks = [[j] for j in maxima]
        links = [{} for _ in maxima[:-1]]
    else:
        if not (0 < settings.prominence < 1 and 0 < settings.radius <= 8):
            raise ValueError("Invalid prominence or linking radius")
        scales = []
        if settings.multiscale:
            scales = [gaussian_filter1d(y, s, axis=1, mode="nearest") for s in (1, 2)]
        peaks = [_peaks(row, [scale[i] for scale in scales], settings.prominence)
                 for i, row in enumerate(y)]
        links = [dict(pair_indices(a, b, settings.radius)) for a, b in zip(peaks, peaks[1:])]
    rows = []
    for i, (a, b) in enumerate(zip(maxima, maxima[1:])):
        label = "quiet"
        if abs(a - b) > 8:
            label = "jump" if settings is None else _classify(i, a, b, y.shape[1], peaks, links)
        rows.append(Transition(i, a, b, label))
    return rows, peaks, links
