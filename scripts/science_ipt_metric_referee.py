"""Check metric exclusion with symmetric IPT path constraints and contrasts."""
import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from science_ipt_metric_check import GRID, KEYS, SCALES, TARGETS, controls, data, verify_dual


SCALE = np.array([float(x) for x in SCALES])
MESH = {"level": "1", "freq": "1024", "length": "6"}
SOURCES = ("atlas_forward", "atlas_reverse")
FEATURES = {
    "point": ((1,), range(5)),
    "first": ((-1, 1), range(4)),
    "second": ((1, -2, 1), range(3)),
}
TERMS = [(kind, j, k) for kind, (_, windows) in FEATURES.items() for j in windows for k in range(3)]
STANDARD = np.array([kind == "point" for kind, _, _ in TERMS])
RULES = {
    "equal": STANDARD,
    "S": np.array([kind == "point" and k == 2 for kind, _, k in TERMS]),
    "delta_S": np.array([kind == "first" and k == 2 for kind, _, k in TERMS]),
    "shape": np.array([(kind, k) in {("first", 2), ("second", 0)} for kind, _, k in TERMS]),
}


def value(row):
    return tuple(float(row[key]) for key in KEYS)


def edges(left, right):
    """One-sided nearest neighbour in either direction, retaining ties."""
    a = np.array([value(r) for r in left])/SCALE
    b = np.array([value(r) for r in right])/SCALE
    dist = np.sum((a[:, None, :]-b[None, :, :])**2, axis=-1)
    return ((dist <= dist.min(axis=1, keepdims=True)+1.e-12)
            | (dist <= dist.min(axis=0, keepdims=True)+1.e-12))


def branch_paths(rows, mode):
    if any(not r for r in rows):
        return
    graph = [edges(a, b) for a, b in zip(rows[:-1], rows[1:], strict=True)] if mode == "graph" else []
    for indices in product(*(range(len(r)) for r in rows)):
        path = [r[i] for r, i in zip(rows, indices, strict=True)]
        if mode == "graph" and any(not e[i, j] for e, i, j in zip(graph, indices[:-1], indices[1:], strict=True)):
            continue
        if mode == "source" and not any(all(r["src"] == s for r in path) for s in SOURCES):
            continue
        yield indices, [value(r) for r in path]


def bank(root, models, hashes):
    banks = defaultdict(dict)
    for name in models:
        groups = defaultdict(list)
        for r in data(root/"nested"/name/"steps.csv", hashes):
            if r["level"] != MESH["level"]:
                continue
            if (r["model"] != name or any(r[k] != v for k, v in MESH.items())
                    or max(float(r["ds"]), 40*float(r["dvf"])) > 3.e-7
                    or float(r["charge_error"]) > 1.e-8):
                raise ValueError("Invalid IPT root")
            groups[round(10*float(r["nu"]))].append(r)
        for mode, shift in product(("all", "graph", "source"), (0, -1, 1)):
            rows = [groups[j+shift] for j in GRID]
            for path_id, path in branch_paths(rows, mode):
                banks[mode][name, shift, path_id] = path
    return banks


def solve(gap, response):
    """Minimize the maximum direct loss gap, expanding weights times box displacements."""
    n, k = gap.shape
    r = response.reshape(n, -1)
    first = np.c_[gap, r, -np.ones(n)]
    if r.shape[1]:
        count = response.shape[-1]
        select = -np.repeat(np.eye(k), count, axis=0)
        identity = np.eye(r.shape[1])
        first = np.vstack([first, np.c_[select, identity, np.zeros(len(select))],
                           np.c_[select, -identity, np.zeros(len(select))]])
    obj = np.zeros(first.shape[1])
    obj[-1] = 1
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options.*threads", category=OptimizeWarning)
        result = linprog(obj, A_ub=first, b_ub=np.zeros(len(first)),
                         A_eq=[np.r_[np.ones(k), np.zeros(r.shape[1]+1)]], b_eq=[1.],
                         bounds=[(0., 1.)]*k+[(None, None)]*(r.shape[1]+1),
                         options={"threads": 1, "primal_feasibility_tolerance": 1.e-9,
                                  "dual_feasibility_tolerance": 1.e-9}, method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    weights = np.maximum(result.x[:k], 0.)
    mixture = np.maximum(-result.ineqlin.marginals[:n], 0.)
    support = np.flatnonzero(mixture)
    w = weights/weights.sum()
    return w, result.x[k:-1], support, mixture[support]/mixture.sum(), result.fun


def qweights(values):
    numbers = [Fraction(round(float(x)*10**10)) for x in values]
    return [v/sum(numbers) for v in numbers]


def features(delta):
    return np.stack([sum(c*delta[..., j+i, k] for i, c in enumerate(FEATURES[kind][0]))**2
                     /(sum(c*c for c in FEATURES[kind][0])*SCALE[k]**2)
                     for kind, j, k in TERMS], axis=-1)


def exact_term(path, point, term):
    kind, j, k = term
    coeff = FEATURES[kind][0]
    a = sum(c*(Fraction(float(path[j+i][k]))-Fraction(float(point[j+i][k]))) for i, c in enumerate(coeff))
    return a**2/(sum(c*c for c in coeff)*SCALES[k]**2)


def exact_feature(path, point):
    return [exact_term(path, point, term) for term in TERMS]


def fixed(candidate, rivals, target, kind):
    """Check all site weights, with an exact direct primal or dual certificate."""
    a = features(candidate-target)
    b = features(rivals-target)
    if kind == "site":
        reduction = np.eye(len(TERMS))[STANDARD]
    elif kind == "channel":
        reduction = np.array([[kind == "point" and j == k for kind, _, j in TERMS] for k in range(3)])/5
    else:
        reduction = np.eye(len(TERMS))
    gap = (a-b)@reduction.T
    w, _, support, votes, estimate = solve(gap, np.empty((*gap.shape, 0)))
    if estimate <= 1.e-8:
        active = [(t, term) for t, term in zip(qweights(w@reduction), TERMS, strict=True) if t]

        def loss(path):
            return sum(t*exact_term(path, target, term) for t, term in active)

        margin = loss(candidate)-min(map(loss, rivals))
    else:
        exact_a = exact_feature(candidate, target)
        exact_mixture = qweights(votes)
        comp = [exact_feature(rivals[j], target) for j in support]
        delta = [v-sum(t*x[i] for t, x in zip(exact_mixture, comp, strict=True))
                 for i, v in enumerate(exact_a)]
        margin = min(sum(Fraction(float(t))*v for t, v in zip(row, delta, strict=True)) for row in reduction)
    if abs(float(margin)-estimate) > 1.e-6:
        raise ArithmeticError("Fixed metric LP and exact re-evaluation disagree")
    if (estimate > 1.e-8 and margin <= 0) or (estimate <= 1.e-8 and margin > 0):
        margin = None
    return dict(margin=float(margin) if margin is not None else None, weights=(w@reduction).tolist(),
                support=support.tolist(), votes=votes.tolist())


def boxed(candidate, rivals, lo, hi):
    midpoint = (lo+hi)/2
    radius = (hi-lo)/2
    diff = candidate-rivals
    gap = np.mean(diff*(candidate+rivals-2*midpoint), axis=1)/SCALE**2
    response = (-2/5)*(diff*radius/SCALE**2).transpose(0, 2, 1)
    w, pos, support, votes, estimate = solve(gap, response)
    if estimate > 1.e-7:
        witnesses = [dict(probability=x, values=rivals[j]) for j, x in zip(support, votes, strict=True)]
        _, exact = verify_dual(candidate, witnesses, lo, hi)
        margin = float(min(exact))
    elif estimate < -1.e-7:
        pos = np.divide(pos.reshape(3, 5), w[:, None], out=np.zeros((3, 5)), where=w[:, None] > 0.)
        point = np.clip(midpoint+np.clip(pos.T, -1., 1.)*radius, lo, hi)
        weights = qweights(w)
        def loss(path):
            return sum(weights[k]*((Fraction(float(p[k]))-Fraction(float(z[k])))/SCALES[k])**2
                       for p, z in zip(path, point, strict=True) for k in range(3))/5
        margin = float(loss(candidate)-min(map(loss, rivals)))
        if margin >= 0.:
            raise ArithmeticError("Incorrect strict recovery")
    else:
        margin = None
    return dict(margin=margin, estimate=float(estimate), weights=w.tolist(), support=support.tolist(),
                votes=votes.tolist(), point=point.tolist() if estimate < -1.e-7 else None)


def status(values):
    if not values:
        return "missing"
    if any(v is not None and v < 0. for v in values):
        return "recovered"
    if all(v is not None and v > 0. for v in values):
        return "excluded"
    return "boundary"


def model_ranks(labels, values, truth, theta):
    name = truth
    scores = {}
    for tag, v in zip(labels, values, strict=True):
        model = tag[0]
        if model not in scores or v < scores[model][0]:
            scores[model] = (float(v), tag)
    order = sorted(scores, key=scores.get)
    best = scores[order[0]][0]
    if name not in scores:
        rank = None
        delta = None
    else:
        delta = scores[name][0]-best
        rank = 1+sum(v[0] < scores[name][0]-1.e-9 for v in scores.values())
    return dict(rank=rank, ties=sum(x[0] <= best+1.e-9 for x in scores.values()), gap=delta,
                best=best, winner=scores[order[0]][1], winner_parameters=theta[order[0]])


def shared(bank_m, center):
    """Use one common diagonal metric for all nominal targets on the fixed axis."""
    labels = list(bank_m)
    paths = np.asarray(list(bank_m.values()))
    targets = {code: np.asarray([center[code, j] for j in GRID]) for code in TARGETS}
    groups = {}
    for code, target in targets.items():
        true = TARGETS[code]
        fits = features(paths-target)
        truth = [j for j, tag in enumerate(labels) if tag[0] == true]
        rivals = [j for j, tag in enumerate(labels) if tag[0] != true]
        groups[code] = [(j, fits[j]-fits[rivals], rivals) for j in truth]
    if any(not g for g in groups.values()):
        return dict(status="missing")

    checked = 0
    lower = float("inf")
    exact = {}

    def exact_at(code, j):
        if (code, j) not in exact:
            exact[code, j] = exact_feature(paths[j], targets[code])
        return exact[code, j]

    for combination in product(*groups.values()):
        gap = np.concatenate([entry[1] for entry in combination])
        indices = [(code, j, k) for code, (j, _, rivals) in zip(groups, combination, strict=True) for k in rivals]
        w, _, support, votes, estimate = solve(gap, np.empty((*gap.shape, 0)))
        if estimate <= 1.e-8:
            weights = qweights(w)
            margins = []
            for code, a, b in indices:
                margin = sum(t*(v-u) for t, v, u in zip(weights, exact_at(code, a), exact_at(code, b), strict=True))
                margins.append(margin)
            if max(margins) <= 0:
                return dict(status="recovered" if max(margins) < 0 else "tie", checks=checked,
                            margin=float(max(margins)), weights=w.tolist(),
                            paths=[labels[j] for j, _, _ in combination])
            return dict(status="boundary", checks=checked, estimate=estimate)
        probabilities = qweights(votes)
        delta = [Fraction(0)]*len(TERMS)
        for idx, p in zip(support, probabilities, strict=True):
            code, a, b = indices[idx]
            delta = [d+p*(v-u) for d, v, u in zip(delta, exact_at(code, a), exact_at(code, b), strict=True)]
        if min(delta) <= 0 or abs(float(min(delta))-estimate) > 1.e-6:
            raise ArithmeticError("Shared dual does not match")
        lower = min(lower, float(min(delta)))
        checked += 1
    return dict(status="excluded", checks=checked, lower=lower)


def run(root):
    hashes = {}
    lo, hi, center = controls(root, hashes)
    models = {r["name"]: {k: float(r[k]) for k in ("theta", "eps", "w0w1")}
              for r in data(root/"instruments/models.csv", hashes)}
    alternatives = defaultdict(dict)
    for r in data(root/"third_results/states.csv", hashes):
        if round(10*float(r["nu"])) == 29:
            alternatives[r["code"]][r["series"]+"_"+r["start"]] = value(r)
    banks = bank(root, models, hashes)
    results = []
    common = {}
    for mode, moved in product(banks, (False, True)):
        bank_m = {key: p for key, p in banks[mode].items() if moved or key[1] == 0}
        names = {k[0] for k in bank_m}
        if not bank_m:
            continue
        for code, true in TARGETS.items():
            truth = {k: p for k, p in bank_m.items() if k[0] == true}
            rivals = [key for key in bank_m if key[0] != true]
            b = np.asarray([bank_m[key] for key in rivals])
            z, low, high = [np.asarray([values[code, j] for j in GRID]) for values in (center, lo, hi)]
            probes = {}
            for kind, index in RULES.items():
                for src, p in alternatives[code].items():
                    obs = z.copy()
                    obs[2] = p
                    cost = features(np.asarray(list(bank_m.values()))-obs)[:, index].mean(axis=-1)
                    probes[kind, src] = model_ranks(bank_m, cost, true, models)

            proofs = {}
            for metric in ("channel", "site", "contrast", "box"):
                proof = []
                for tag, path in truth.items():
                    x = np.asarray(path)
                    p = boxed(x, b, low, high) if metric == "box" else fixed(x, b, z, metric)
                    p["target"] = tag
                    p["rivals"] = [rivals[k] for k in p.pop("support")]
                    proof.append(p)
                margins = [p["margin"] for p in proof]
                proofs[metric] = dict(status=status(margins),
                                      minimum=min((x for x in margins if x is not None), default=None),
                                      certificates=proof)
            control = None
            if truth:
                x = np.asarray(next(iter(truth.values())))
                control = fixed(x, b, x, "channel")["margin"]
                if control is None or control > 0.:
                    raise ArithmeticError("Synthetic identity rejected")

            r = dict(mode=mode, moved=moved, code=code, available=len(names), truth_paths=len(truth),
                     paths=len(bank_m), missing=sorted(models.keys()-names), target_parameters=models[true],
                     control=control, probes={"/".join(k): p for k, p in probes.items()}, proofs=proofs)
            results.append(r)
            print(mode, int(moved), code, len(names), len(truth), len(bank_m),
                  " ".join(f"{m}={f['status']}({f['minimum']})" for m, f in proofs.items()),
                  " ".join(f"{k[0]}:{p['rank']}/{p['winner'][0]}" for k, p in probes.items()
                           if k[1] == "third_ct_low"), flush=True)
        if not moved:
            common[mode] = shared(bank_m, center)
            print("shared", mode, common[mode], flush=True)
    return dict(hashes=hashes, terms=TERMS, records=results, shared=common)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    result = run(args.root)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
