"""Reprofile all probe calibrations after one mirrored filling-row swap across the bank."""

import argparse
import gzip
from itertools import product
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

from cascade_hunters.io import data_dir
from numba import njit, prange, get_num_threads
import numpy as np

from cascade_matcher import Calibration, Matcher
from cascade_matcher.benchmark import PARAMETERS, _case_result, _metrics, dev_cases
from cascade_matcher.physical import (
    ENERGY_OFFSETS, SHIFT_MAX, SHIFT_STEP, TIP_SLOPES, PhysicalSearch, _gate_hypotheses, _nearest,
)
from scripts.science_ipt_probe_impact import (
    GRID, MODES, N_CANDIDATES, N_CASES, build_library, digest, json_dump, read_atlas, read_json, require,
)

ENDPOINTS = ("archive_matched", "eighth")
NODES = len(GRID)
SCENARIOS = 2 + 2 * NODES
ENERGY_PAIRS = list(product(ENERGY_OFFSETS, TIP_SLOPES))
WARMTHS = (0., 1., 2.)
SCORE_ATOL = 1e-7


@njit(parallel=True)
def row_paths(dot_a, dot_b, power_a, power_b, obs_norm, node_of_row, nu_indices, shifts):
    """Accumulate the two endpoints and the same row's contribution to each endpoint."""
    scores = np.full((len(node_of_row), SCENARIOS), -np.inf)
    best = np.zeros(scores.shape, dtype=np.int32)
    for i in prange(len(node_of_row)):
        delta_dot = np.zeros(NODES)
        delta_power = np.zeros(NODES)
        for energy in range(shifts.shape[0]):
            for hypothesis in range(shifts.shape[1]):
                delta_dot[:] = 0.
                delta_power[:] = 0.
                total_a, total_b, norm_a, norm_b = 0., 0., 0., 0.
                for gate in range(shifts.shape[2]):
                    nu = nu_indices[i, hypothesis, gate]
                    shift = shifts[energy, hypothesis, gate]
                    node = node_of_row[i, nu]
                    da = np.float64(dot_a[i, gate, nu, shift])
                    db = np.float64(dot_b[i, gate, nu, shift])
                    pa = np.float64(power_a[i, nu, shift])
                    pb = np.float64(power_b[i, nu, shift])
                    total_a += da
                    total_b += db
                    norm_a += pa
                    norm_b += pb
                    delta_dot[node] += db - da
                    delta_power[node] += pb - pa

                path = energy * shifts.shape[1] + hypothesis
                score_a = total_a / (obs_norm * np.sqrt(norm_a) + 1e-12)
                score_b = total_b / (obs_norm * np.sqrt(norm_b) + 1e-12)
                if score_a > scores[i, 0]:
                    scores[i, 0], best[i, 0] = score_a, path
                if score_b > scores[i, 1]:
                    scores[i, 1], best[i, 1] = score_b, path

                for node in range(NODES):
                    sa = 2 + node
                    sb = sa + NODES
                    da, dp = delta_dot[node], delta_power[node]
                    swapped_a = (total_a + da) / (obs_norm * np.sqrt(max(0., norm_a + dp)) + 1e-12)
                    swapped_b = (total_b - da) / (obs_norm * np.sqrt(max(0., norm_b - dp)) + 1e-12)
                    if swapped_a > scores[i, sa]:
                        scores[i, sa], best[i, sa] = swapped_a, path
                    if swapped_b > scores[i, sb]:
                        scores[i, sb], best[i, sb] = swapped_b, path
    return scores, best


def case_paths(search, case):
    gate = np.asarray(case.sample["gate"], dtype=float)
    require(np.allclose(np.diff(gate), 1., atol=1e-6, rtol=0), case.id)
    observed = search.observation(case.sample, False)
    offsets, slopes = np.array(ENERGY_PAIRS).T[:, :, None, None]
    groups = []
    for support in np.unique(search.supports):
        members = np.flatnonzero(search.supports == support)
        parameters, filling = _gate_hypotheses(gate, support, True)
        nu_indices = np.empty((len(members), *filling.shape), dtype=np.int8)
        for j, i in enumerate(members):
            nu_indices[j] = _nearest(search.cascades[i].nu, filling)
        shifts = np.rint((offsets + slopes * filling) / SHIFT_STEP).astype(np.int16) + SHIFT_MAX
        groups.append((members, parameters, nu_indices, shifts.clip(0, 2 * SHIFT_MAX)))
    return observed.astype(np.float32), np.linalg.norm(observed), groups


def profile(banks, paths, node_of_row):
    observed, norm, groups = paths
    scores = np.empty((len(node_of_row), SCENARIOS))
    best = np.empty(scores.shape + (2,), dtype=np.int32)
    for members, parameters, nu_indices, shifts in groups:
        for start in range(0, len(members), 16):
            window = slice(start, start + 16)
            idx = members[window]
            evidence = []
            for matrix, power in banks:
                templates = matrix.reshape(matrix.shape[0], *power.shape)[:, idx]
                group_power = np.ascontiguousarray(power[idx])
                dot = observed @ np.ascontiguousarray(templates.reshape(matrix.shape[0], -1))
                corr = dot.reshape(len(observed), *group_power.shape).transpose(1, 0, 2, 3)
                evidence.extend((np.ascontiguousarray(corr), group_power))
            dot_a, pa, dot_b, pb = evidence
            scores[idx], fit = row_paths(dot_a, dot_b, pa, pb, norm, node_of_row[idx], nu_indices[window], shifts)
            energy, gate = np.divmod(fit, len(parameters))
            best[idx, :, 0] = energy
            best[idx, :, 1] = gate
    return scores, best


def rank_profiles(matcher, cases, archive, eighth):
    require(all(np.array_equal(a.nu, b.nu) for a, b in zip(archive, eighth, strict=True)),
            "Endpoint filling axes differ")
    search = PhysicalSearch(matcher)
    search.cascades = archive
    require(np.array_equal(search.supports, [cascade.nu[-1] for cascade in archive]), "Changed support")
    nodes = np.full((len(archive), 2 * NODES - 1), -1, dtype=np.int16)
    for i, cascade in enumerate(archive):
        require(np.array_equal(cascade.nu, -cascade.nu[::-1]), matcher.names[i])
        indices = np.searchsorted(GRID, np.abs(cascade.nu))
        require(np.array_equal(np.asarray(GRID)[indices], np.abs(cascade.nu)), matcher.names[i])
        nodes[i, :len(indices)] = indices
    calibrations = []
    shape = (len(cases), len(archive), SCENARIOS)
    maxima = np.full(shape, -np.inf)
    fits = np.zeros(shape + (3,), dtype=np.int32)
    for warm_index, warmth in enumerate(WARMTHS):
        start = perf_counter()
        banks = []
        for bank in (archive, eighth):
            search.cascades = bank
            banks.append(search._make_bank(warmth, False, SHIFT_MAX))
        print(f"warmth {warmth:g}: banks built in {perf_counter() - start:.1f}s", flush=True)
        for n, case in enumerate(cases):
            paths = case_paths(search, case)
            if warm_index == 0:
                calibrations.append({i: params for members, params, *_ in paths[2] for i in members})
            score, fit = profile(banks, paths, nodes)
            update = score > maxima[n]
            maxima[n][update] = score[update]
            fits[n, ..., :2][update] = fit[update]
            fits[n, ..., 2][update] = warm_index
            if (n + 1) % 10 == 0:
                print(f"warmth {warmth:g}: {n + 1}/{len(cases)} in {perf_counter() - start:.1f}s", flush=True)
        del banks
    return maxima, fits, calibrations


def score_cases(matcher, cases, labels, scores, fits, calibrations):
    details, rankings = [], []
    for case, scores_case, fit, parameters in zip(cases, scores, fits, calibrations, strict=True):
        # Stable sort preserves the same candidate order as Matcher.rank.
        ranking = np.argsort(-scores_case, kind="stable")
        candidates = []
        for i in ranking:
            energy, gate, warm_index = fit[i]
            warmth = WARMTHS[warm_index]
            calibration = Calibration(*map(float, parameters[i][gate]), *map(float, ENERGY_PAIRS[energy]),
                                      c_weight=min(.15 * warmth, .3), energy_resolution=warmth)
            candidates.append(matcher._candidate(matcher.names[i], scores_case[i], calibration))
        row = _case_result(case, candidates, labels)
        truth_index = row["truth_rank"] - 1
        truth_score = candidates[truth_index].score
        row["truth_score"] = truth_score
        row["truth_gap"] = truth_score - candidates[int(truth_index == 0)].score
        details.append(row)
        rankings.append([[entry.name, entry.score] for entry in candidates])
    return details, rankings


def verify_endpoint(details, ranking, reference, mode):
    recorded = {row["id"]: row for row in reference["probe"]["cases"]}
    require(recorded.keys() == {row["id"] for row in details}, f"Reference IDs differ: {mode}")
    max_score_error = 0.
    max_gap_error = 0.
    ranking_ties = 0
    for current, ranked in zip(details, ranking, strict=True):
        key = current["id"]
        prior = recorded[key]
        require(all(prior[field] == current[field] for field in ("truth", "prediction", "exact", "near")),
                f"Reference endpoint decision changed: {mode} {key}")
        for field in ("score_gap", "near_score_gap", "truth_score"):
            error = abs(prior[field] - current[field])
            require(error <= SCORE_ATOL, f"Reference endpoint {field} differs: {mode} {key}: {error:.3g}")
            max_gap_error = max(max_gap_error, error)
        prior_ranking = reference["probe_scores"][key]
        by_name = dict(prior_ranking)
        require(by_name.keys() == {name for name, _ in ranked}, key)
        error = max(abs(score - by_name[name]) for name, score in ranked)
        require(error <= SCORE_ATOL, f"Reference endpoint score differs: {mode} {key}: {error:.3g}")
        max_score_error = max(max_score_error, error)
        for (name, _), (other, _) in zip(ranked, prior_ranking, strict=True):
            if name != other:
                require(abs(by_name[name] - by_name[other]) <= SCORE_ATOL,
                        f"Reference endpoint ranking differs: {mode} {key} {name} {other}")
                ranking_ties += 1
    return dict(max_score_error=max_score_error, max_gap_error=max_gap_error, tied_rank_positions=ranking_ties)


def paired_stats(old, new, target):
    result = {"n": len(old), "wins_changed": [], "endpoint_recovered": [], "hybrid_only": [],
              **{field + suffix: [] for field in ("exact", "near") for suffix in ("_gains", "_losses")}}
    result["param_switches"] = {param: 0 for param in PARAMETERS}
    result["param_abs_error_delta"] = {param: 0. for param in PARAMETERS}
    truth_gap_deltas = []
    for a, b, c in zip(old, new, target, strict=True):
        key = a["id"]
        require(key == b["id"] == c["id"], key)
        if a["prediction"] != b["prediction"]:
            result["wins_changed"].append(key)
            without = "endpoint_recovered" if b["prediction"] == c["prediction"] else "hybrid_only"
            result[without].append(key)
        for field in ("exact", "near"):
            if a[field] != b[field]:
                result[field + ("_gains" if b[field] else "_losses")].append(key)
        for param in PARAMETERS:
            result["param_switches"][param] += a["prediction"][param] != b["prediction"][param]
            result["param_abs_error_delta"][param] += (b["absolute_error"][param] - a["absolute_error"][param]) / len(old)
        truth_gap_deltas.append((key, b["truth_gap"] - a["truth_gap"]))
    result["max_abs_truth_gap_delta"] = max(truth_gap_deltas, key=lambda pair: abs(pair[1]))
    result["median_truth_gap_delta"] = np.median([delta for _, delta in truth_gap_deltas])
    return result


def summary(old, new, target):
    stats = paired_stats(old, new, target)
    before, after = _metrics(old), _metrics(new)
    stats["metrics"] = after
    stats["weighted_delta"] = after["weighted_score"] - before["weighted_score"]
    groups = {}
    for a, b, c in zip(old, new, target, strict=True):
        source = a["truth"]["cascade"]
        if source not in groups:
            groups[source] = ([], [], [])
        for group, row in zip(groups[source], (a, b, c), strict=True):
            group.append(row)
    stats["by_source"] = {
        name: {"truth": group[0][0]["truth"], **paired_stats(*group)}
        for name, group in sorted(groups.items())
    }
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--atlas", type=Path, default=Path("outputs/resolution_full02"))
    parser.add_argument("--archive-reference", type=Path, required=True)
    parser.add_argument("--eighth-reference", type=Path, required=True)
    args = parser.parse_args(argv)
    root = data_dir()
    require(not args.output.resolve().is_relative_to(root.resolve()), "Write results outside source data")
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    matcher = Matcher()
    labels = {r["name"]: {key: r[key] for key in PARAMETERS} for r in matcher.baseline.index}
    require(len(labels) == N_CANDIDATES and len({tuple(row.values()) for row in labels.values()}) == len(labels),
            "Expected 86 unique parameter triples")
    cases = list(dev_cases())
    require(len(cases) == N_CASES and all(labels[c.answer["cascade"]] == {k: c.answer[k] for k in PARAMETERS}
                                          for c in cases), "Expected 60 labeled open cases")
    hashes = {name: digest(root / "theory" / "ipt" / (name + ".npz")) for name in matcher.names}
    atlas = read_atlas(args.atlas, hashes)
    libraries, coverage = [], {}
    for mode in ENDPOINTS:
        lib, coverage[mode], _ = build_library(matcher.names, hashes, *MODES[mode], atlas)
        libraries.append(list(lib.values()))
    references = [args.archive_reference, args.eighth_reference]
    json_dump(args.output / "run.json", dict(command=sys.argv, data_dir=str(root), revision=os.environ["STUDY_REVISION"],
              python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
              cpu=next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                        if line.startswith("model name")), None),
              numba_threads=get_num_threads(), blas_threads=os.environ.get("OPENBLAS_NUM_THREADS"), seed=None,
              grid=GRID, energies=ENERGY_PAIRS, warmth=WARMTHS, score_atol=SCORE_ATOL, coverage=coverage,
              archive=hashes, dev_answers=digest(root / "pseudo" / "dev" / "answers.csv"),
              dev={c.id: {key: digest(root / "pseudo" / "dev" / c.id / (key + ".npy"))
                          for key in ("gate", "bias", "didv")} for c in cases},
              sources={str(f): digest(f) for f in (Path(__file__), Path(sys.modules[PhysicalSearch.__module__].__file__),
                       Path(sys.modules[build_library.__module__].__file__), args.atlas / "inputs.json", *references)}))
    print(f"Prepared {len(cases)} cases and libraries in {perf_counter() - start:.1f}s", flush=True)
    scores, fits, calibrations = rank_profiles(matcher, cases, *libraries)
    endpoints = []
    checks = {}
    for i, (mode, reference) in enumerate(zip(ENDPOINTS, references, strict=True)):
        details, ranking = score_cases(matcher, cases, labels, scores[:, :, i], fits[:, :, i], calibrations)
        checks[mode] = verify_endpoint(details, ranking, read_json(reference), mode)
        endpoints.append(details)
    print(f"Endpoint checks passed: {checks}", flush=True)
    results = {"endpoint_checks": checks, "endpoint_metrics": dict(zip(ENDPOINTS, map(_metrics, endpoints)))}
    path = args.output / "cases.jsonl.gz"
    with gzip.open(path, "xt", encoding="utf-8") as output:
        for index, source in enumerate(ENDPOINTS):
            other = ENDPOINTS[1 - index]
            key = f"{source}_to_{other}"
            old, target = endpoints[index], endpoints[1 - index]
            stats = {"full": summary(old, target, target), "rows": {}}
            results[key] = stats
            for case in old:
                output.write(json.dumps(dict(base=source, nu=None, **case), allow_nan=False) + "\n")
            for node, nu in enumerate(GRID):
                scenario = 2 + index * NODES + node
                new, _ = score_cases(matcher, cases, labels, scores[:, :, scenario], fits[:, :, scenario], calibrations)
                stats["rows"][f"{nu:.1f}"] = summary(old, new, target)
                for case in new:
                    output.write(json.dumps(dict(base=source, nu=nu, **case), allow_nan=False) + "\n")
    results["seconds"] = perf_counter() - start
    json_dump(args.output / "summary.json", results)
    print(f"Completed {len(cases)} cases x {SCENARIOS} libraries in {results['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
