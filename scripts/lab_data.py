"""Rank a public dev map on demand. Only the axes and dI/dV enter either search."""

import os
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import cascade_hunters as ch
import numpy as np
from cascade_hunters.baseline import DV, EMAX, STEP, prep

from cascade_matcher import Matcher


class LabData:
    """Keep the matcher and a small cache of rankings, not 86 maps per request."""

    def __init__(self):
        root = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
        if not root.is_absolute() or not root.is_dir():
            raise RuntimeError("Set CASCADE_HUNTERS_DATA to the absolute local snapshot path")
        self._dev = root / "pseudo/dev"
        self._ids = tuple(ch.pseudo_ids("dev"))
        if len(self._ids) != 60 or "pe_2659" not in self._ids:
            raise ValueError("Expected the 60 dev cases from snapshot 1f0c22f")
        self._matcher = Matcher()

    def samples(self) -> list[str]:
        return list(self._ids)

    def templates(self) -> tuple[str, ...]:
        return self._matcher.names

    @lru_cache(maxsize=4)
    def _rank(self, sample_id):
        if sample_id not in self._ids:
            raise ValueError("Unknown dev sample")
        sample = {
            key: np.load(self._dev / sample_id / f"{key}.npy", allow_pickle=False).astype(float)
            for key in ("gate", "bias", "didv")
        }
        rankings = {}
        for method in ("baseline", "probe"):
            ranked = self._matcher.rank(sample, method=method)
            rankings[method] = {c.name: (rank, c) for rank, c in enumerate(ranked, 1)}
        return sample, rankings

    def models(self, sample_id, name):
        """Both renderings of the same physical template, in column-mean units."""
        sample, rankings = self._rank(sample_id)
        if name not in rankings["probe"]:
            raise ValueError("Unknown template")
        gate = sample["gate"]
        template = self._matcher.baseline.cand[name]
        # Use the exact bin selection in the organisers' Baseline.scores.
        cols = np.clip(np.rint((gate / DV + 4) / STEP).astype(int), 0, template.shape[1] - 1)
        _, candidate = rankings["probe"][name]
        # Reuse the same centred float32 bank that supplied the Probe scores.
        aligned = self._matcher._physical.aligned_template(
            self._matcher.names.index(name), gate, candidate.calibration, use_current=False
        )
        return {
            "baseline": template[:, cols].tolist(),
            "probe": (aligned.T.astype(float) + 1).tolist(),
        }

    def compare(self, sample_id: str) -> dict:
        sample, rankings = self._rank(sample_id)
        candidates = []
        for name, (rank, candidate) in rankings["probe"].items():
            base_rank, base = rankings["baseline"][name]
            candidates.append({
                "name": name,
                "theta": candidate.theta,
                "eps": candidate.eps,
                "w0w1": candidate.w0w1,
                "baseline": {"rank": base_rank, "score": base.score},
                "probe": {"rank": rank, "score": candidate.score},
                "calibration": asdict(candidate.calibration),
            })
        winner = candidates[0]["name"]
        bias = self._matcher.baseline.bias
        return {
            "gate": sample["gate"].tolist(),
            "bias": bias[np.abs(bias) <= EMAX].tolist(),
            "observed": prep(sample["didv"], bias).tolist(),
            "candidates": candidates,
            "models": self.models(sample_id, winner),
            # For display only. Neither ranking nor the initial selection uses answers.
            "source": ch.dev_answers()[sample_id]["cascade"],
        }
