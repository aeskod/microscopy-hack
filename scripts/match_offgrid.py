"""Blind comparison on held-out physical cascades or prediction on a single map."""

import argparse
from collections import defaultdict
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from cascade_hunters._pseudo_set import LEVELS, PROFILES, params_for
from cascade_hunters._pseudoexp import Grid, make_pseudo
from cascade_hunters.baseline import Baseline
from cascade_hunters.io import load_theory

if __package__:
    from .download_data import DATA, REVISION, verify_snapshot
else:
    from download_data import DATA, REVISION, verify_snapshot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cascade_matcher import Matcher
from cascade_matcher.benchmark import PARAMETERS
from cascade_matcher.offgrid import lines, predict


def folds(points):
    """Keep immediate neighbours in the library for every eligible axis."""
    neighbours = defaultdict(set)
    axes = defaultdict(list)
    for key, group in lines(points):
        for a, b in zip(group, group[1:]):
            neighbours[a].add(b)
            neighbours[b].add(a)
        for name in group[1:-1]:
            axes[name].append(key)
    groups = []
    for name in sorted(axes):
        for group in groups:
            if neighbours[name].isdisjoint(group):
                group[name] = axes[name]
                break
        else:
            groups.append({name: axes[name]})
    return groups


def restricted(baseline, held):
    subset = copy(baseline)
    subset.index = [r for r in baseline.index if r["name"] not in held]
    subset.cand = {n: v for n, v in baseline.cand.items() if n not in held}
    return Matcher(subset)


def evaluate(seed):
    baseline = Baseline()
    points = {r["name"]: {k: r[k] for k in PARAMETERS} for r in baseline.index}
    rng = np.random.default_rng(seed)
    rows = []
    for fold, held in enumerate(folds(points)):
        matcher = restricted(baseline, held)
        for name, axes in held.items():
            theory = load_theory(name)
            for level, scale in LEVELS.items():
                draw = int(rng.integers(2**31))
                noise = np.random.default_rng(draw)
                params = params_for(PROFILES["mixed"], scale, noise, jitter=(.7, 1.3))
                data = make_pseudo(theory, params, Grid.like("wong2020-low"), noise, max_nu_gap=.151)
                sample = {k: data[k].astype(np.float32) for k in ("gate", "bias", "didv")}
                result = predict(matcher, sample)
                rows.append(dict(fold=fold, name=name, axes=axes, truth=points[name],
                                 level=level, draw=draw, **result))
        print(f"Fold {fold}: {len(held)} excluded, {len(rows)} maps so far", file=sys.stderr)
        del matcher
    return rows


def metrics(rows):
    stats = {}
    for key in PARAMETERS:
        eligible = [r for r in rows if key in r["axes"]]
        for mode, subset in (("all", rows), ("interior", eligible)):
            errors = {m: np.array([abs(r[m][key] - r["truth"][key]) for r in subset])
                      for m in ("discrete", "continuous", "joint")}
            out = dict(n=len(subset), mae={k: float(v.mean()) for k, v in errors.items()})
            for method in ("continuous", "joint"):
                diff = errors[method] - errors["discrete"]
                out[method] = dict(better=int(sum(diff < -1e-10)), worse=int(sum(diff > 1e-10)))
            stats[f"{key}_{mode}"] = out
    return stats


def provenance():
    files = [Path(__file__), *sorted((ROOT / "src/cascade_matcher").glob("*.py"))]
    return dict(command=sys.argv, python=platform.python_version(), numpy=np.__version__,
                cpu=platform.platform(), snapshot=REVISION,
                commits={d: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / d,
                                                    text=True).strip()
                         for d in (".", "external/cascade-hunters")},
                sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026121811)
    parser.add_argument("--sample", type=Path, help="Directory with bias.npy, gate.npy and didv.npy")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    data = Path(os.environ.get("CASCADE_HUNTERS_DATA", DATA)).expanduser().resolve()
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(data) or output.is_relative_to(DATA.resolve()):
        parser.error("Use a new output file outside the dataset")
    os.environ["CASCADE_HUNTERS_DATA"] = str(data)
    verify_snapshot(data)
    if args.sample:
        sample = {k: np.load(args.sample / f"{k}.npy", allow_pickle=False)
                  for k in ("gate", "bias", "didv")}
        result = predict(Matcher(), sample)
    else:
        info = provenance()
        rows = evaluate(args.seed)
        result = dict(info=info, seed=args.seed, profile="mixed", metrics=metrics(rows), rows=rows)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result.get("metrics", result), indent=2))


if __name__ == "__main__":
    main()
