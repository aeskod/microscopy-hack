"""Paired out-of-distribution checks of the frozen 5/6 matcher on hard mixed data."""
import argparse
import csv
import json
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import cascade_hunters as ch
import numpy as np
from cascade_hunters.forward import Grid, LEVELS, PROFILES, make_pseudo, params_for
from cascade_hunters.io import data_dir
from cascade_hunters.score import score
from scipy.ndimage import map_coordinates

from cascade_matcher import Matcher
from cascade_matcher.hybrid import choose

CONDITIONS = {
    "control": 0,
    "gate_V": (.75, 2.5),
    "bias_mV": (1., 4.),
    "clip_quantile": (.98, .85),
}


def variants(sample, phase):
    """Apply one perturbation at a time. The reported axes stay fixed."""
    yield "control", sample
    gate, bias, signal = (sample[k] for k in ("gate", "bias", "didv"))
    y, x = np.indices(signal.shape, dtype=float)
    # Two oscillations per scan. Pin the gate endpoints to keep its support.
    t = (gate - gate[0]) / (gate[-1] - gate[0])
    wave = np.sin(4 * np.pi * t + phase)
    for kind in ("gate_V", "bias_mV"):
        for size in CONDITIONS[kind]:
            if kind == "gate_V":
                coords = y, x + size * wave * np.sin(np.pi * t) / (gate[1] - gate[0])
            else:
                coords = y + size * wave / (bias[1] - bias[0]), x
            values = map_coordinates(signal, coords, order=1, mode="nearest")
            yield f"{kind}_{size}", dict(sample, didv=values)
    for q in CONDITIONS["clip_quantile"]:
        yield f"clip_{q}", dict(sample, didv=np.minimum(signal, np.quantile(signal, q)))


def generate(names, seed):
    for i, name in enumerate(names):
        rng = np.random.default_rng([seed, i])
        params = params_for(PROFILES["mixed"], LEVELS["hard"], rng, jitter=(.7, 1.3))
        raw = make_pseudo(ch.load_theory(name), params, Grid.like("wong2020-low"), rng, max_nu_gap=.151)
        sample = {k: raw[k].astype(np.float32) for k in ("bias", "gate", "didv")}
        for condition, measured in variants(sample, rng.uniform(0, 2 * np.pi)):
            yield i, condition, measured


@cache
def matcher():
    return Matcher()


def rank(job):
    measured, votes = job
    engine = matcher()
    pair = engine.rank(measured, method="probe", limit=2)
    refined = engine._physical.refine_tie(measured, pair, [engine.names[i] for i in votes])
    tie = engine.names.index(max(refined, key=lambda c: c.score).name) if refined else None
    return *(engine.names.index(c.name) for c in pair), tie


def evaluate(cases, index, answers):
    """Use the competition scorer for each paired group including its control."""
    groups = {}
    for (truth, label, _), pred in zip(cases, answers, strict=True):
        group = groups.setdefault(label, {})
        if int(truth) in group:
            raise ValueError("Duplicate theory in condition")
        group[int(truth)] = index[pred]
    target = {i: dict(row, level="hard") for i, row in enumerate(index)}
    results = {}
    for label, predictions in groups.items():
        if predictions.keys() != target.keys():
            raise ValueError("Incomplete condition")
        metrics = score(predictions, target)["hard"]
        n = metrics["n"]
        results[label] = dict(n=n, exact=round(metrics["exact"] * n), near=round(metrics["near"] * n),
                              outside=n-round(metrics["near"] * n), missing=metrics["missing"])
    return results


def run(args):
    import torch
    from cnn_bench import spectrum
    from cnn_scale_data import sha
    from download_data import REVISION, verify_snapshot
    from hybrid_infer import CHECKPOINTS, predict

    if args.out.resolve().is_relative_to(data_dir().resolve()):
        raise ValueError("Output must be outside the dataset")
    verify_snapshot(data_dir())
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    index = ch.theory_index()
    names = [r["name"] for r in index]
    sources = [Path(__file__), *Path("src/cascade_matcher").glob("*.py"),
               *(Path("scripts") / f"{s}.py" for s in ("hybrid_infer", "cnn_scale_train",
                                                      "cnn_scale_metrics", "cnn_bench"))]
    protocol = dict(seed=args.seed, conditions=CONDITIONS, profile="hard/mixed", command=sys.argv,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    sha256={p.name: sha(p) for p in sources}, data=REVISION, weights=CHECKPOINTS,
                    python=platform.python_version(), cpu=platform.machine(), os=platform.platform(),
                    torch=torch.__version__, numpy=np.__version__)
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    cases = list(generate(names, args.seed))
    images = np.stack([spectrum(s) for _, _, s in cases])
    votes, _ = predict(images, args.weights)
    jobs = zip((s for _, _, s in cases), votes.T, strict=True)
    print(f"Ranking {len(cases)} samples", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        ranks = list(pool.map(rank, jobs, chunksize=4))
    probe, runner, ties = zip(*ranks, strict=True)
    hybrid = choose(probe, runner, votes)
    with (args.out / "predictions.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "truth", "probe", "runner", "tie", "hybrid", *[f"vote_{i}" for i in range(6)]])
        for j, (truth, label, _) in enumerate(cases):
            if ties[j] is not None:
                hybrid[j] = ties[j]
            writer.writerow([label, names[truth], names[probe[j]], names[runner[j]], ties[j] is not None,
                             names[hybrid[j]], *(names[i] for i in votes[:, j])])
    report = {"hybrid": evaluate(cases, index, hybrid), "probe": evaluate(cases, index, probe)}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026121819)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args())
