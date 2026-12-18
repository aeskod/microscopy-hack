"""Combine the first two Probe candidates with six independent model votes."""

import numpy as np


def choose(probe, runner, votes):
    """Return the runner-up only where at least five models selected it.

    All predictions are indices into the same theory grid, in the same sample
    order. Each row of votes belongs to one model.
    """
    probe, runner, votes = map(np.asarray, (probe, runner, votes))
    if probe.ndim != 1 or runner.shape != probe.shape or votes.shape != (6, probe.size):
        raise ValueError("Expected Probe shapes (n,), (n,) and votes shape (6, n)")
    for indices in (probe, runner, votes):
        if indices.dtype.kind not in "iu" or np.any(indices < 0):
            raise ValueError("Predictions must be non-negative integer grid indices")
    support = np.count_nonzero(votes == runner, axis=0)
    return np.where(support >= 5, runner, probe)
