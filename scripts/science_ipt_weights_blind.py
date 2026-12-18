"""Exact simplex clipping for the three-channel IPT inverse problem."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction as F
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path

CHANNELS = ("mu_c", "nf", "midpoint")
SCALES = tuple(map(F, (".5", ".003", ".003")))
POINTS = tuple(map(F, ("2.7", "2.8", "2.9", "3.0", "3.1")))
MIDDLE = F("2.9")
AXIS = (-2, -1, 0, 1, 2)
MODELS = {
    "A": "th1.02_xi10_eps6",
    "B": "th1.00_xi10_eps7",
    "C": "th1.00_xi10_eps10",
    "D": "th1.08_xi10_eps4",
    "R": "th1.06_xi10_eps6",
}
VARIANTS = (
    ("third_ct", "low"),
    ("third_ct", "high"),
    ("third_deep", "low"),
    ("third_deep", "high"),
)
SIMPLEX = tuple(tuple(F(i == j) for j in range(3)) for i in range(3))


def load(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def tuple_at(row):
    return tuple(F(row[key]) / scale for key, scale in zip(CHANNELS, SCALES, strict=True))


def read_bank(folder):
    by_model, omitted, hashes = {}, {}, {}
    for path in sorted(folder.glob("*/steps.csv")):
        name = path.parent.name
        hashes[name] = digest(path)
        by_point = defaultdict(list)
        for row in load(path):
            nu = F(row["nu"])
            if row["level"] == "1" and nu in POINTS:
                if (row["model"], row["length"], row["freq"]) != (name, "6", "1024"):
                    raise ValueError(f"Inconsistent row in {path}")
                by_point[nu].append((int(row["index"]), row["excluded"] == "True", tuple_at(row)))
        if missing := set(POINTS) - by_point.keys():
            omitted[name] = [float(nu) for nu in sorted(missing)]
            continue
        by_model[name] = list(product(*(by_point[nu] for nu in POINTS)))
    if not set(MODELS.values()) <= by_model.keys():
        raise ValueError("A generating model is unavailable")
    return by_model, omitted, hashes


def read_targets(path):
    indexed = {}
    for row in load(path):
        nu = F(row["nu"])
        key = row["code"], row["series"], row["start"], nu
        if key in indexed:
            raise ValueError(f"Duplicate target {key}")
        indexed[key] = row
    for code in MODELS:
        nominal = [indexed[code, "third_ct", "low", nu] for nu in POINTS]
        for series, start in VARIANTS:
            rows = nominal.copy()
            rows[POINTS.index(MIDDLE)] = indexed[code, series, start, MIDDLE]
            yield code, f"{series}/{start}", rows


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def clip(polygon, normal, threshold=0):
    """Retain normal · weight >= threshold, including singleton boundaries."""
    result = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        da, db = dot(normal, a) - threshold, dot(normal, b) - threshold
        if da >= 0:
            result.append(a)
        if (da < 0 < db) or (db < 0 < da):
            q = da / (da - db)
            result.append(tuple(x + q*(y - x) for x, y in zip(a, b, strict=True)))
    return tuple(dict.fromkeys(result))


def geometry(constraints, threshold=0):
    polygon = SIMPLEX
    cutting = []
    for entry in constraints:
        normal = entry[2]
        updated = clip(polygon, normal, threshold)
        if polygon != updated:
            cutting.append(entry)
        polygon = updated
        if not polygon:
            return polygon, cutting
    return polygon, cutting


def reduced_certificate(cuts, threshold=0):
    """Keep only constraints needed to empty the simplex."""
    for i in reversed(range(len(cuts))):
        other = cuts[:i] + cuts[i+1:]
        if not geometry(other, threshold)[0]:
            cuts = other
    return cuts


def scores(candidate, target, loss):
    residuals = [tuple(x-y for x, y in zip(entry[2], y0, strict=True))
                 for entry, y0 in zip(candidate, target, strict=True)]
    columns = list(zip(*residuals, strict=True))
    if loss == "L1":
        return tuple(sum(map(abs, col)) for col in columns)
    result = [dot(col, col) for col in columns]
    if loss == "affine":
        mu = columns[0]
        result[0] -= sum(mu)**2 / len(mu) + dot(mu, AXIS)**2 / dot(AXIS, AXIS)
    return tuple(result)


def difference(original, competitor):
    return tuple(t - s for s, t in zip(original, competitor, strict=True))


def interval_difference(original_path, competitor_path, original_score, competitor_score, radii):
    """Upper bound on every competing-minus-true score channel in a target box."""
    result = list(difference(original_score, competitor_score))
    for true, other, radius in zip(original_path, competitor_path, radii, strict=True):
        for j, (x, y, r) in enumerate(zip(true[2], other[2], radius, strict=True)):
            result[j] += 2*abs(x - y)*r
    return tuple(result)


def root_ids(candidate):
    return tuple(row[0] for row in candidate)


def ranking(candidates, weights):
    return sorted((min(dot(weights, score) for _, score in combos), model)
                  for model, combos in candidates.items())


def solve(bank, name, target, loss="L2", radii=None):
    candidates = {model: [(roots, scores(roots, target, loss)) for roots in combos]
                  for model, combos in bank.items()}
    equal_scores = ranking(candidates, (F(1, 3),)*3)
    competitors = [(model, path, score) for model, combos in candidates.items() if model != name
                   for path, score in combos]
    possible, impossible = [], []
    for true_path, true_score in candidates[name]:
        normals = [
            (model, root_ids(path), difference(true_score, score) if radii is None
             else interval_difference(true_path, path, true_score, score, radii))
            for model, path, score in competitors
        ]
        normals.sort(key=lambda x: max(x[2]))
        polygon, cutting = geometry(normals)
        if polygon:
            mean = tuple(sum(coordinates)/len(polygon) for coordinates in zip(*polygon, strict=True))
            possible.append((min(dot(n, mean) for _, _, n in normals), root_ids(true_path), mean))
        else:
            impossible.append((root_ids(true_path), reduced_certificate(cutting)))
    best = max(possible, default=None)
    return {
        "path_count": len(candidates[name]),
        "possible_paths": len(possible),
        "strict_paths": sum(margin > 0 for margin, _, _ in possible),
        "witness": best,
        "certificates": impossible,
        "equal_winner": equal_scores[0],
        "equal_truth": next((i, score) for i, (score, model) in enumerate(equal_scores, 1) if model == name),
    }


def target_box(rows, mu_c):
    """Scenario with frozen μc perturbed by an independent, prescribed radius."""
    return [(mu_c / SCALES[0], 3*F(row["se_nf"]) / SCALES[1],
             (3*F(row["se_midpoint"]) + F(row["bound"])) / SCALES[2]) for row in rows]


def filter_competitors(bank, name):
    filtered = {model: [path for path in paths if not any(root[1] for root in path)]
                for model, paths in bank.items()}
    clean_truth = len(filtered[name])
    filtered[name] = bank[name]
    return {model: paths for model, paths in filtered.items() if paths}, clean_truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    states = args.source / "third_results/states.csv"
    bank, omitted, hashes = read_bank(args.source / "nested")
    report = {
        "hashes": {"states": digest(states), "nested": hashes, "code": digest(Path(__file__))},
        "inputs": {"model_count": len(bank), "paths": {name: len(paths) for name, paths in bank.items()},
                   "omitted": omitted,
                   "paths_with_excluded_roots": {name: sum(any(r[1] for r in path) for path in paths)
                                                  for name, paths in bank.items()}},
        "results": {},
    }
    nominal_l1_weights = {}
    for code, variant, rows in read_targets(states):
        name = MODELS[code]
        target = [tuple_at(row) for row in rows]
        result = {"verified": [row["verified"] for row in rows], "seed": [int(row["seed"]) for row in rows]}
        for loss in ("L2", "L1"):
            result[loss] = solve(bank, name, target, loss)
        if variant == "third_ct/low":
            result["affine"] = solve(bank, name, target, "affine")
            filtered, clean_truth = filter_competitors(bank, name)
            screen = solve(filtered, name, target)
            result["screen"] = dict(models=len(filtered), clean_truth=clean_truth, **screen)
            if result["L1"]["strict_paths"]:
                nominal_l1_weights[code] = result["L1"]["witness"][2]
            if not result["L2"]["possible_paths"]:
                result["boxes"] = {r: solve(bank, name, target, radii=target_box(rows, F(r)))
                                   for r in ("0", ".05", ".25", ".5")}
        if code in nominal_l1_weights:
            candidates = {model: [(p, scores(p, target, "L1")) for p in paths]
                          for model, paths in bank.items()}
            order = ranking(candidates, nominal_l1_weights[code])
            result["nominal_l1_transfer"] = {
                "top_two": order[:2],
                "rank": next(i for i, (_, model) in enumerate(order, 1) if model == name),
            }
        report["results"][f"{code}/{variant}"] = result
        print(code, variant, " ".join(f"{k}:{result[k]['possible_paths']}"
                                     for k in ("L2", "L1", "affine") if k in result), flush=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
