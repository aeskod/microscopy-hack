"""Seeded profiles with known events, separate calibration and evaluation."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .experiment import BIAS
from .peak_tracks import Settings, analyze, pair_indices


KINDS = ("smooth", "exchange", "merge", "edge", "dropout", "vanish", "noise",
         "step7", "step8", "step9", "jump", "crowded", "jump_edge", "replacement")
NOISE = (0.05, 0.35, 0.85)
N_COLUMNS = 15


@dataclass(frozen=True)
class Example:
    values: np.ndarray
    index: int
    before: float
    after: float
    positive: bool


def example(seed, kind, noise, repeat):
    """Simulate independent maps except for explicitly indistinguishable twins."""
    source = "jump" if kind == "replacement" else kind
    rng = np.random.default_rng([seed, KINDS.index(source), NOISE.index(noise), repeat])
    i = int(rng.integers(4, 10))
    t = np.arange(N_COLUMNS) - i - 0.5
    sign = rng.choice([-1, 1])
    width = rng.uniform(1.3, 3.5)
    height = rng.uniform(4, 8)
    position = rng.integers(-6, 7) + rng.uniform(-0.45, 0.45)
    slope = rng.uniform(-0.45, 0.45)
    center = position + slope * t
    gap = rng.integers(12, 24)
    positive = kind in ("step9", "jump", "crowded", "jump_edge")
    y = 3.0 + rng.uniform(-0.012, 0.012) * BIAS + rng.uniform(-0.05, 0.05) * t[:, None]

    def add(mu, amplitude, sigma=width):
        offset = BIAS - np.asarray(mu)[..., None]
        y[:] += np.asarray(amplitude)[..., None] * np.exp(-0.5 * (offset / sigma)**2)

    if kind.startswith("step") or kind in ("jump", "replacement", "crowded", "jump_edge"):
        if kind.startswith("step"):
            gap = int(kind[-1])
        # Identical slope on both sides. Exact step at the transition.
        center = position + slope * (t - 0.5 * np.sign(t)) + sign * gap * (t > 0)
        if kind == "jump_edge":
            center += sign * (rng.integers(34, 37) - gap) - position
        add(center, height)
        if kind == "crowded":
            add(position - sign * rng.uniform(7, 16) + 0.2 * t, height * rng.uniform(0.55, 1))
    elif kind == "exchange":
        balance = 0.33 * np.tanh(t / rng.uniform(0.5, 2))
        add(center, height * (1 - balance))
        add(center + sign * gap, height * (1 + balance), rng.uniform(1.3, 3.5))
    elif kind == "merge":
        separation = np.minimum(11, 1.7 * abs(t))
        add(center - separation, height * (1 - 0.2 * np.tanh(t)))
        add(center + separation, height * (1 + 0.2 * np.tanh(t)))
    elif kind == "edge":
        add(sign * (36 + 1.5 * t), height)
        add(center, height * 0.8)
    elif kind in ("dropout", "vanish"):
        visible = (t < 0) | ((kind == "dropout") & (t > 2))
        add(center, height * visible)
        add(center + sign * gap, 0.7 * height)
    elif kind == "smooth":
        add(center, height)
    elif kind != "noise":
        raise ValueError(kind)
    # Both white noise and an AR(1) disturbance along the filling axis.
    correlated = rng.normal(size=y.shape)
    for j in range(1, N_COLUMNS):
        correlated[j] = 0.8 * correlated[j - 1] + 0.6 * correlated[j]
    y += noise * (0.8 * rng.normal(size=y.shape) + 0.6 * correlated)
    return Example(y, i, float(center[i]), float(center[i + 1]), positive)


def score(sample, rows, include_unknown=False):
    detected = [r.index for r in rows if r.label == "jump" or (include_unknown and r.uncertain)]
    pairs = pair_indices([sample.index] if sample.positive else [], detected)
    result = dict(truth=int(sample.positive), candidates=sum(r.candidate for r in rows),
                  unknown=sum(r.uncertain for r in rows), tp=len(pairs),
                  fp=len(detected) - len(pairs), exact=0, error_mv=None, error_columns=None,
                  target=sample.index, label=rows[sample.index].label,
                  detections=" ".join(map(str, detected)))
    if pairs:
        i, j = pairs[0]
        r = rows[j]
        result.update(exact=int(i == j), error_columns=abs(i - j),
                      error_mv=float((abs(BIAS[r.before] - sample.before)
                                      + abs(BIAS[r.after] - sample.after)) / 2))
    return result


def trials(seed, repeats, methods, review=False):
    for kind, noise, repeat in product(KINDS, NOISE, range(repeats)):
        sample = example(seed, kind, noise, repeat)
        for name, settings in methods.items():
            rows, _, _ = analyze(sample.values, settings)
            meta = dict(kind=kind, noise=noise, repeat=repeat)
            yield dict(**meta, method=name, **score(sample, rows))
            if review and settings is not None:
                yield dict(**meta, method=name + "_review", **score(sample, rows, True))


def summarize(rows):
    n = len(rows)
    counts = {key: sum(r[key] for r in rows)
              for key in ("truth", "candidates", "unknown", "tp", "fp", "exact")}
    truth, candidates, tp = (counts[k] for k in ("truth", "candidates", "tp"))
    errors = [r["error_mv"] for r in rows if r["tp"]]
    return dict(maps=n, **counts, sensitivity=tp / truth if truth else None,
                fp_per_map=counts["fp"] / n, fp_maps=sum(r["fp"] > 0 for r in rows),
                unknown_fraction=counts["unknown"] / (n * (N_COLUMNS - 1)),
                unknown_candidates=counts["unknown"] / candidates if candidates else None,
                mae_mv=float(np.mean(errors)) if tp else None,
                mae_columns=(tp - counts["exact"]) / tp if tp else None)


def tune(seed, repeats):
    """Minimize false calls within five percentage points of interior baseline recall."""
    methods = {"argmax": None}
    for multi, prom, radius in product((False, True), (0.04, 0.08, 0.14, 0.2, 0.28, 0.36), (4, 6)):
        methods[f"{'scale' if multi else 'local'}_{prom}_{radius}"] = Settings(prom, radius, multi)
    results = list(trials(seed, repeats, methods))
    table = {k: summarize([r for r in results if r["method"] == k]) for k in methods}
    selected = {"argmax": None}
    for key, metric in table.items():
        interior = [r for r in results if r["method"] == key and r["kind"] != "jump_edge"]
        metric["interior_recall"] = summarize(interior)["sensitivity"]
    floor = table["argmax"]["interior_recall"] - 0.05
    for name in ("local", "scale"):
        def rank(k):
            metric = table[k]
            return (max(0, floor - metric["interior_recall"]), metric["fp"],
                    metric["unknown"], -metric["tp"], k)

        best = min((k for k in methods if k.startswith(name)), key=rank)
        selected[name] = methods[best]
    return selected, table
