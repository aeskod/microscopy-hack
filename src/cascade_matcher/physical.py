"""Search instrument distortions using the public forward model."""

from dataclasses import replace
from itertools import product

import numpy as np
from cascade_hunters.baseline import DV, EMAX, prep
from cascade_hunters.forward import broaden
from cascade_hunters.io import load_theory
from numba import njit
from scipy.ndimage import gaussian_filter1d


EXPERIMENTS = {
    "edges": (False, False, False, False, False),
    "quadratic": (True, False, False, False, False),
    "bias": (True, True, False, False, False),
    "tip": (True, True, True, False, False),
    "probe": (True, True, True, True, False),
    "current": (True, True, True, True, True),
}
QUADRATICS = np.array([-.13, -.1, -.075, -.05, -.025, 0, .025, .05, .075, .1, .13])
ENERGY_OFFSETS = np.array([-1.5, -.75, 0, .75, 1.5])
TIP_SLOPES = np.array([-1.25, -.9, -.55, -.25, 0, .25, .55, .9, 1.25])
SHIFT_STEP = .5
SHIFT_MAX = 13


@njit
def _best_paths(correlation, power, obs_norm, maps, nu_index, shifts):
    """Accumulate each path without allocating a map-by-calibration-by-gate tensor."""
    scores = np.full(len(maps), -np.inf)
    best_gate = np.zeros(len(maps), dtype=np.int64)
    best_energy = np.zeros(len(maps), dtype=np.int64)
    for row, map_index in enumerate(maps):
        for energy in range(shifts.shape[0]):
            for hypothesis in range(shifts.shape[1]):
                dot, norm_sq = 0., 0.
                for gate in range(shifts.shape[2]):
                    nu = nu_index[row, hypothesis, gate]
                    shift = shifts[energy, hypothesis, gate]
                    dot += correlation[map_index, gate, nu, shift]
                    norm_sq += power[map_index, nu, shift]
                score = dot / (obs_norm * np.sqrt(norm_sq) + 1e-12)
                if score > scores[row]:
                    scores[row] = score
                    best_gate[row] = hypothesis
                    best_energy[row] = energy
    return scores, best_gate, best_energy


def filling_at_gate(gate, offset, scale, quadratic):
    """Invert the monotone branch of the quadratic gate calibration."""
    linear = DV * scale
    delta = gate - offset
    return 2 * delta / (linear + np.sqrt(linear**2 + 4 * quadratic * delta))


def _gate_hypotheses(gate, support, allow_quadratic, *, refine=False):
    # The last observed gate is within one sampling interval of the
    # theoretical endpoint. Off-grid hypotheses outside the physical range
    # are discarded with slack for quantization of the search parameters.
    fractions = (0, .25, .5, .75, .999)
    q_values = QUADRATICS if allow_quadratic else [0.]
    if refine:
        fractions = np.r_[np.arange(20) / 20, .999]
        if allow_quadratic:
            q_values = np.arange(-26, 27) / 200
    left, right, quadratic = np.array(list(product(fractions, fractions, q_values))).T
    lo = gate[0] - left
    hi = gate[-1] + right
    scale = (hi - lo) / (2 * support * DV)
    offset = (hi + lo) / 2 - quadratic * support**2
    good = (np.abs(scale - 1) <= .085) & (np.abs(offset) <= 1.55)
    if not np.any(good):
        # Keep a score for every theory map, even if its support would
        # require a lever arm outside the competition's expected range.
        good[np.argmin(np.abs(scale - 1) + np.abs(offset) / (4 * DV))] = True
    parameters = np.column_stack((offset[good], scale[good], quadratic[good]))
    filling = filling_at_gate(gate, *parameters.T[:, :, None])
    return parameters, filling


def _nearest(axis, points):
    midpoints = (axis[:-1] + axis[1:]) / 2
    return np.searchsorted(midpoints, points, side="left")


def _normalize_columns(values, spacing, sigma):
    values = np.clip(values, 0, None)
    values /= values.mean(axis=-1, keepdims=True) + 1e-12
    values = gaussian_filter1d(values, sigma / spacing, axis=-1)
    return values - values.mean(axis=-1, keepdims=True)


class PhysicalSearch:
    """Score every physical cascade on bounded gate and bias hypotheses."""

    def __init__(self, matcher):
        self.matcher = matcher
        self.bias = matcher.baseline.bias
        self.cascades = [load_theory(name) for name in matcher.names]
        self.supports = np.array([cascade.nu[-1] for cascade in self.cascades])
        self.template_sets = {}

    def _make_bank(self, warmth, use_current, shift_max):
        shifts = SHIFT_STEP * np.arange(-shift_max, shift_max + 1)
        spectral_axis = self.bias[None, :] - shifts[:, None]
        norm_spacing = self.bias[1] - self.bias[0]
        if use_current:
            mask = np.abs((self.bias[1:] + self.bias[:-1]) / 2) <= EMAX
        else:
            mask = np.abs(self.bias) <= EMAX

        templates = np.zeros((len(self.cascades), 81, len(shifts), mask.sum()), dtype=np.float32)
        for i, cascade in enumerate(self.cascades):
            values = cascade.Af
            if warmth:
                values = broaden(
                    values + min(.15 * warmth, .3) * cascade.Ac,
                    cascade.w, 2.5 * warmth, 1.25 * warmth, warmth,
                )
            energy_index = np.searchsorted(cascade.w, spectral_axis).clip(1, cascade.w.size - 1)
            lo, hi = cascade.w[energy_index - 1], cascade.w[energy_index]
            weight = (spectral_axis - lo) / (hi - lo)
            sampled = values[:, energy_index - 1] * (1 - weight) + values[:, energy_index] * weight
            if use_current:
                sampled = (sampled[:, :, 1:] + sampled[:, :, :-1]) / 2
            templates[i, :len(cascade.nu)] = _normalize_columns(
                sampled[:, :, mask], norm_spacing, 1.5,
            )
        weights = np.square(templates).sum(axis=-1)
        flattened = np.ascontiguousarray(templates.reshape(-1, mask.sum()).T)
        return flattened, weights

    def _bank(self, warmth, use_current, shift_max):
        key = warmth, use_current, shift_max
        if key not in self.template_sets:
            self.template_sets[key] = self._make_bank(*key)
        return self.template_sets[key]

    def observation(self, sample, use_current):
        if use_current:
            current = np.asarray(sample["current"], dtype=float)
            midpoints = (self.bias[1:] + self.bias[:-1]) / 2
            observed = np.diff(current, axis=0)[np.abs(midpoints) <= EMAX].T
            return _normalize_columns(observed, self.bias[1] - self.bias[0], 1.5)
        observed = prep(sample["didv"], self.bias).T
        return observed - observed.mean(axis=-1, keepdims=True)

    def aligned_template(self, index, gate, calibration, use_current):
        """Recover the fitted (gate, bias) map for a probe/current candidate."""
        fit = calibration
        filling = filling_at_gate(gate, fit.gate_offset, fit.gate_scale, fit.gate_quadratic)
        columns = _nearest(self.cascades[index].nu, filling)
        shifts = np.rint((fit.bias_offset + fit.tip_slope * filling) / SHIFT_STEP).astype(int)
        shifts = np.clip(shifts + SHIFT_MAX, 0, 2 * SHIFT_MAX)
        matrix, power = self._bank(fit.energy_resolution, use_current, SHIFT_MAX)
        bank = matrix.T.reshape(*power.shape, -1)
        return bank[index, columns, shifts]

    def refine_tie(self, sample, pair, votes):
        """Refit the top two only for a 3–3 split, preserving order on equal scores."""
        first, second = pair
        if len(votes) != 6 or first.name == second.name:
            raise ValueError("Expected six theory names and two different candidates")
        if not all(sum(v == c.name for v in votes) == 3 for c in pair):
            return None
        return tuple(self.refine_gate(sample, c) for c in pair)

    def refine_gate(self, sample, candidate):
        """Refit only the gate grid, keeping this Probe candidate's energy fit."""
        index = self.matcher.names.index(candidate.name)
        gate = np.asarray(sample["gate"], dtype=float)
        params, filling = _gate_hypotheses(gate, self.supports[index], True, refine=True)
        fit = candidate.calibration
        results = self._search_bank(
            self.observation(sample, False), [(np.array([index]), params, filling)],
            fit.energy_resolution, [(fit.bias_offset, fit.tip_slope)], False, SHIFT_MAX,
        )
        score, (offset, scale, quadratic), _, _ = results[index]
        if score <= candidate.score:
            return candidate
        updated = replace(fit, gate_offset=float(offset), gate_scale=float(scale),
                          gate_quadratic=float(quadratic))
        return replace(candidate, score=float(score), calibration=updated)

    def _search_bank(self, observed, group_hypotheses, warmth, energy_pairs, use_current, shift_max):
        template_matrix, power = self._bank(warmth, use_current, shift_max)
        correlation = np.ascontiguousarray(
            (observed.astype(np.float32) @ template_matrix).reshape(
                len(observed), *power.shape
            ).transpose(1, 0, 2, 3)
        )
        obs_norm = np.linalg.norm(observed)
        offsets, slopes = np.array(energy_pairs).T[:, :, None, None]

        results = {}
        for indices, parameters, filling in group_hypotheses:
            nu_index = np.stack([_nearest(self.cascades[i].nu, filling) for i in indices])
            shifts = np.rint((offsets + slopes * filling) / SHIFT_STEP).astype(np.int16)
            shifts = np.clip(shifts + shift_max, 0, 2 * shift_max)
            score, best_gate, best_energy = _best_paths(
                correlation, power, obs_norm, indices, nu_index, shifts
            )
            for i, value, gate_fit, energy_fit in zip(indices, score, best_gate, best_energy):
                results[i] = value, parameters[gate_fit], energy_pairs[energy_fit], warmth
        return results

    def rank(self, sample, method):
        from .matcher import Calibration

        gate = np.asarray(sample["gate"], dtype=float)
        if gate.size < 2 or not np.allclose(np.diff(gate), 1, atol=1e-6, rtol=0):
            raise ValueError("physical search expects the clipped official gate grid (1 V spacing)")
        quadratic, bias, tip, probe, use_current = EXPERIMENTS[method]
        energy_pairs = list(product(ENERGY_OFFSETS if bias else [0.], TIP_SLOPES if tip else [0.]))
        shift_max = SHIFT_MAX if tip else (3 if bias else 0)
        group_hypotheses = [
            (np.flatnonzero(self.supports == support), *_gate_hypotheses(gate, support, quadratic))
            for support in np.unique(self.supports)
        ]
        observed = self.observation(sample, use_current)
        winners = self._search_bank(observed, group_hypotheses, 0., energy_pairs, use_current, shift_max)
        if probe:
            for warmth in (1., 2.):
                fits = self._search_bank(observed, group_hypotheses, warmth, energy_pairs, use_current, shift_max)
                for i, fit in fits.items():
                    if fit[0] > winners[i][0]:
                        winners[i] = fit
        candidates = []
        for i, (score, gate_fit, bias_fit, warmth) in winners.items():
            calibration = Calibration(*map(float, gate_fit), *map(float, bias_fit))
            calibration = replace(calibration, c_weight=min(.15 * warmth, .3), energy_resolution=warmth)
            candidates.append(self.matcher._candidate(self.matcher.names[i], score, calibration))
        return candidates
