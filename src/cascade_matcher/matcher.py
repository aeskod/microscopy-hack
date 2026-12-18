"""Rank physical cascades by fitting the instrument calibration to each map."""

from dataclasses import dataclass

import numpy as np
from cascade_hunters.baseline import DV, STEP, Baseline, prep


@dataclass(frozen=True, slots=True)
class Calibration:
    """Gate in V and bias in mV, parameterized in the forward direction."""

    gate_offset: float = 0.0
    gate_scale: float = 1.0
    gate_quadratic: float = 0.0
    bias_offset: float = 0.0
    tip_slope: float = 0.0
    c_weight: float = 0.0
    energy_resolution: float = 0.0
    filling_smear: float = 0.0
    background_slope: float = 0.0


@dataclass(frozen=True, slots=True)
class Candidate:
    name: str
    theta: float
    eps: float
    w0w1: float
    score: float
    calibration: Calibration


class Matcher:
    """Reuse the theory templates across maps. Sample metadata is ignored."""

    def __init__(self, baseline=None):
        self.baseline = Baseline() if baseline is None else baseline
        self.names = tuple(self.baseline.cand)
        self._labels = {row["name"]: row for row in self.baseline.index}
        self._physical = None
        self._templates = np.stack(tuple(self.baseline.cand.values()))
        self._flat = np.ascontiguousarray(self._templates.transpose(1, 0, 2)).reshape(
            self._templates.shape[1], -1
        )
        self._sum = self._templates.sum(axis=1)
        self._sum_sq = np.square(self._templates).sum(axis=1)
        self._offsets, self._scales = (
            values.ravel()
            for values in np.meshgrid(
                np.linspace(-1.5, 1.5, 13), np.linspace(0.92, 1.08, 17), indexing="ij"
            )
        )

    def _candidate(self, name, score, calibration):
        row = self._labels[name]
        return Candidate(name, row["theta"], row["eps"], row["w0w1"], float(score), calibration)

    def _affine(self, observed, gate):
        filling = (gate[None, :] - self._offsets[:, None]) / (DV * self._scales[:, None])
        cols = np.clip(np.rint((filling + 4) / STEP).astype(np.intp), 0, self._templates.shape[-1] - 1)
        centered = observed - observed.mean()
        dots = (centered.T @ self._flat).reshape(gate.size, len(self.names), -1).transpose(1, 0, 2)
        gate_index = np.arange(gate.size)
        numerator = dots[:, gate_index, cols].sum(axis=-1)
        sums = self._sum[:, cols].sum(axis=-1)
        sums_sq = self._sum_sq[:, cols].sum(axis=-1)
        template_norm = np.sqrt(np.maximum(sums_sq - np.square(sums) / observed.size, 0))
        scores = numerator / (np.linalg.norm(centered) * template_norm + 1e-12)
        best = scores.argmax(axis=1)
        return [
            self._candidate(name, scores[i, j], Calibration(self._offsets[j], self._scales[j]))
            for i, (name, j) in enumerate(zip(self.names, best))
        ]

    def rank(self, sample, method="affine", limit=None):
        """Return one score and fitted calibration per candidate, in descending order."""
        bias = np.asarray(sample["bias"], dtype=float)
        gate = np.asarray(sample["gate"], dtype=float)
        channel = "current" if method == "current" else "didv"
        values = np.asarray(sample[channel], dtype=float)
        if bias.shape != self.baseline.bias.shape or not np.allclose(bias, self.baseline.bias, atol=1e-5, rtol=0):
            raise ValueError("sample bias must match the template bias grid")
        if gate.ndim != 1 or not gate.size or values.shape != (bias.size, gate.size):
            raise ValueError(f"expected {channel} with shape (n_bias, n_gate)")
        if not np.isfinite(gate).all() or not np.isfinite(values).all():
            raise ValueError(f"gate and {channel} must be finite")
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        if method == "baseline":
            candidates = [
                self._candidate(name, score, Calibration())
                for name, score in self.baseline.scores(values, gate).items()
            ]
        elif method == "affine":
            candidates = self._affine(prep(values, self.baseline.bias), gate)
        else:
            from .physical import EXPERIMENTS, PhysicalSearch

            if method not in EXPERIMENTS:
                raise ValueError(f"unknown method: {method}")
            if self._physical is None:
                self._physical = PhysicalSearch(self)
            candidates = self._physical.rank(sample, method)
        return sorted(candidates, key=lambda candidate: candidate.score, reverse=True)[:limit]
