"""Evaluate matchers on the labeled dev split or independent synthetic maps."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from math import ceil, isfinite
from statistics import mean
from time import perf_counter

import cascade_hunters as ch
import numpy as np
from cascade_hunters._pseudo_set import LEVELS, PROFILES, params_for
from cascade_hunters._pseudoexp import Grid, make_pseudo
from cascade_hunters.io import data_dir
from cascade_hunters.score import score as official_score
from scipy.stats import rankdata

REPLAY_SEED = 412835
REPLAY_REPEATS = 20
PARAMETERS = ("theta", "eps", "w0w1")
MEASUREMENTS = ("bias", "gate", "didv", "current")


@dataclass(frozen=True)
class Case:
    id: str
    sample: dict
    answer: dict
    nuisance: dict | None = None


def dev_cases(*, channels=("didv", "current")) -> Iterator[Case]:
    """Load exactly the public dev maps and the corresponding official labels."""
    if not channels or not set(channels) <= {"didv", "current"}:
        raise ValueError("Expected didv and/or current")
    answers = ch.dev_answers()
    ids = ch.pseudo_ids("dev")
    if set(ids) != answers.keys():
        raise ValueError("Official dev sample IDs and answer IDs differ")
    for pid in ids:
        # load_pseudo always opens both channels, even for a single-channel run.
        folder = data_dir() / "pseudo" / "dev" / pid
        measured = {key: np.load(folder / f"{key}.npy", allow_pickle=False).astype(float)
                    for key in ("bias", "gate", *channels)}
        yield Case(pid, measured, answers[pid])


def synthetic_cases(baseline, *, seed=REPLAY_SEED, repeats=REPLAY_REPEATS,
                    current_noise=None) -> Iterator[Case]:
    """Replay the original sample order, or draw new maps with an independent seed."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if current_noise is not None and (not isfinite(current_noise) or current_noise < 0):
        raise ValueError("current_noise must be finite and non-negative")
    rng = np.random.default_rng(seed)
    names = list(baseline.cand)
    labels = {row["name"]: {key: row[key] for key in PARAMETERS} for row in baseline.index}
    index = 0
    for level, scale in LEVELS.items():
        for profile, families in PROFILES.items():
            for _ in range(repeats):
                name = str(rng.choice(names))
                realization = np.random.default_rng(rng.integers(2**31))
                nuisance = params_for(families, scale, realization, jitter=(0.7, 1.3))
                if current_noise is not None:
                    # make_pseudo draws the same noise variates even when sigma is zero.
                    nuisance["current_noise"] = current_noise
                measured = make_pseudo(ch.load_theory(name), nuisance, Grid.like("wong2020-low"),
                                       realization, max_nu_gap=0.151)
                sample = {key: measured[key].astype(np.float32).astype(np.float64)
                          for key in ("gate", "didv", "current")}
                sample["bias"] = measured["bias"]
                answer = dict(labels[name], cascade=name, level=level, profile=profile)
                index += 1
                yield Case(f"synthetic_{index:04d}", sample, answer, nuisance)


def _near(left, right):
    # The tolerances here match the scorer implementation, including its rounding allowances.
    return (abs(left["theta"] - right["theta"]) <= 0.021
            and abs(left["eps"] - right["eps"]) <= 1.0001
            and abs(left["w0w1"] - right["w0w1"]) < 1e-6)


def _case_result(case, ranked, labels):
    if not ranked:
        raise ValueError(f"No candidates returned for {case.id}")
    best = ranked[0]
    predicted = labels[best.name]
    answer = case.answer
    single = official_score({case.id: predicted}, {case.id: answer})[answer["level"]]
    truth_rank = next((i for i, c in enumerate(ranked, 1) if c.name == answer["cascade"]), None)
    near_rank = next((i for i, c in enumerate(ranked, 1) if _near(labels[c.name], answer)), None)
    different = next((c for c in ranked[1:] if not _near(labels[c.name], predicted)), None)
    score = float(best.score)
    if not isfinite(score):
        raise ValueError(f"Non-finite winning score for {case.id}")

    def gap(candidate):
        return score - float(candidate.score) if candidate is not None and isfinite(candidate.score) else None

    result = {
        "id": case.id,
        "level": answer["level"],
        "profile": answer["profile"],
        "truth": {key: answer[key] for key in ("cascade", *PARAMETERS)},
        "prediction": dict(predicted, cascade=best.name),
        "absolute_error": {key: abs(predicted[key] - answer[key]) for key in PARAMETERS},
        "exact": bool(single["exact"]),
        "near": bool(single["near"]),
        "truth_rank": truth_rank,
        "near_rank": near_rank,
        "ranked_count": len(ranked),
        "score": score,
        "score_gap": gap(ranked[1] if len(ranked) > 1 else None),
        "near_score_gap": gap(different),
        "calibration": asdict(best.calibration) if best.calibration is not None else None,
    }
    if case.nuisance is not None:
        result["truth_nuisance"] = case.nuisance
    return result


def _metrics(rows):
    submission = {row["id"]: row["prediction"] for row in rows}
    answers = {row["id"]: dict(row["truth"], level=row["level"]) for row in rows}
    official = official_score(submission, answers)
    exact = sum(row["exact"] for row in rows)
    near = sum(row["near"] for row in rows)
    count = len(rows)
    return {
        "n": count,
        "exact": exact,
        "near": near,
        "near_only": near - exact,
        "miss": count - near,
        "exact_rate": exact / count,
        "near_rate": near / count,
        "weighted_score": 100 * official["overall"],
        "mean_absolute_error": {key: mean(row["absolute_error"][key] for row in rows) for key in PARAMETERS},
        "truth_top_k": {str(k): sum(row["truth_rank"] is not None and row["truth_rank"] <= k for row in rows)
                        for k in (1, 3, 5)},
        "near_top_k": {str(k): sum(row["near_rank"] is not None and row["near_rank"] <= k for row in rows)
                       for k in (1, 3, 5)},
    }


def _confidence(rows, field, outcome):
    """Measure discrimination and empirical accuracy when retaining high-margin predictions."""
    pairs = sorted(((row[field], row[outcome]) for row in rows if row[field] is not None), reverse=True)
    n = len(pairs)
    hits = sum(hit for _, hit in pairs)
    auc = None
    if 0 < hits < n:
        ranks = rankdata([value for value, _ in pairs])
        positive_rank_sum = sum(rank for rank, (_, hit) in zip(ranks, pairs) if hit)
        auc = float((positive_rank_sum - hits * (hits + 1) / 2) / (hits * (n - hits)))
    retained = []
    if pairs:
        for target in (0.5, 0.8, 1.0):
            threshold = pairs[ceil(n * target) - 1][0]
            above = [hit for value, hit in pairs if value >= threshold]
            retained.append(dict(target=target, n=len(above), coverage=len(above) / len(rows),
                                 min_gap=threshold, hit_rate=sum(above) / len(above)))
    return dict(n=n, auroc=auc, retained=retained)


def _report(rows, elapsed):
    by_level, by_profile, by_level_profile = {}, {}, {}
    for row in rows:
        level, profile = row["level"], row["profile"]
        by_level.setdefault(level, []).append(row)
        by_profile.setdefault(profile, []).append(row)
        by_level_profile.setdefault(level, {}).setdefault(profile, []).append(row)
    return {
        "overall": _metrics(rows),
        "by_level": {level: _metrics(group) for level, group in by_level.items()},
        "by_profile": {profile: _metrics(group) for profile, group in by_profile.items()},
        "by_level_profile": {
            level: {profile: _metrics(group) for profile, group in profiles.items()}
            for level, profiles in by_level_profile.items()
        },
        "confidence": {
            "score_gap_for_exact": _confidence(rows, "score_gap", "exact"),
            "near_score_gap_for_near": _confidence(rows, "near_score_gap", "near"),
        },
        "miss_ids": [row["id"] for row in rows if not row["near"]],
        "ranking_seconds": elapsed,
        "cases": rows,
    }


def evaluate(matcher, cases: Iterable[Case], *, methods: Sequence[str],
             progress: Callable[[int], None] | None = None) -> dict:
    """Run each method on each case and compare its results with the first method."""
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Supply at least one method and avoid duplicate names")
    labels = {row["name"]: {key: row[key] for key in PARAMETERS} for row in matcher.baseline.index}
    rows = {method: [] for method in methods}
    elapsed = dict.fromkeys(methods, 0.0)
    seen = set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"Duplicate case ID {case.id}")
        seen.add(case.id)
        measured = {key: case.sample[key] for key in MEASUREMENTS if key in case.sample}
        for method in methods:
            start = perf_counter()
            ranked = matcher.rank(measured, method=method, limit=None)
            elapsed[method] += perf_counter() - start
            rows[method].append(_case_result(case, ranked, labels))
        if progress is not None:
            progress(len(seen))
    if not seen:
        raise ValueError("No benchmark cases supplied")

    reports = {method: _report(rows[method], elapsed[method]) for method in methods}
    reference = methods[0]
    comparisons = {}
    for method in methods[1:]:
        change = reports[method]["overall"]["weighted_score"] - reports[reference]["overall"]["weighted_score"]
        comparison = {"reference": reference, "weighted_score_delta": change}
        pairs = list(zip(rows[reference], rows[method], strict=True))
        for outcome in ("exact", "near"):
            comparison[f"{outcome}_gains"] = sum(not old[outcome] and new[outcome] for old, new in pairs)
            comparison[f"{outcome}_losses"] = sum(old[outcome] and not new[outcome] for old, new in pairs)
        comparisons[method] = comparison
    return dict(methods=reports, comparisons=comparisons)
