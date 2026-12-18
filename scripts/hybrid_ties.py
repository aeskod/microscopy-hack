"""Replay the cases where the networks split 3–3 on Probe's top two."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from cascade_hunters._pseudo_set import LEVELS, PROFILES, params_for
from cascade_hunters._pseudoexp import Grid, make_pseudo
from cascade_matcher import Matcher
from cascade_matcher.physical import filling_at_gate
from cnn_bench import spectrum
from contest100_cpu import NAMES, theory
from hybrid_infer import CHECKPOINTS, predict

SEED = 2026121803


def generate(row):
    level, profile, label, seed = row
    rng = np.random.default_rng(seed)
    params = params_for(PROFILES[profile], LEVELS[level], rng, jitter=(.7, 1.3))
    pe = make_pseudo(theory(label), params, Grid.like(), rng, max_nu_gap=.151)
    return {k: pe[k].astype(np.float32).astype(float) for k in ("gate", "bias", "didv")}


def stress(weights, out):
    # A targeted comparison on both sides of the disputed pair, with new RNG streams.
    names = ["th1.06_w0.7_xi10_eps6", "th1.08_w0.7_xi10_eps6"]
    rows = [("hard", "miscalibrated", NAMES.index(name), [SEED, i, j])
            for i in range(2000) for j, name in enumerate(names)]
    images = np.stack([spectrum(generate(row)) for row in rows])
    votes, _ = predict(images, weights)
    np.savez(out/"stress.npz", votes=votes)
    for i, row in enumerate(rows):
        if sorted(np.unique(votes[:, i], return_counts=True)[1]) == [3, 3]:
            yield i, row, votes[:, i].tolist()


def original(folder):
    with (folder/"predictions.csv").open() as stream:
        for i, r in enumerate(csv.DictReader(stream)):
            pair = [int(r["probe"]), int(r["runner"])]
            votes = [int(r[k]) for k in CHECKPOINTS]
            if all(votes.count(k) == 3 for k in pair):
                yield i, (r["level"], r["profile"], int(r["truth"]), int(r["seed"])), votes


def holdout(folder):
    rows = [r[1:] for c in json.loads((folder/"holdout.json").read_text())["contests"]
            for r in c["rows"]]
    with np.load(folder/"predictions.npz") as data:
        votes = data["votes"]
        mask = ((votes == data["probe"]).sum(0) == 3) & ((votes == data["runner"]).sum(0) == 3)
        for i in np.flatnonzero(mask):
            yield int(i), rows[i], votes[:, i].tolist()


def diagnose(search, sample, candidate):
    gate = sample["gate"]
    obs = search.observation(sample, False)
    i = NAMES.index(candidate.name)
    fit = candidate.calibration
    template = search.aligned_template(i, gate, fit, False).astype(float)
    nu = filling_at_gate(gate, fit.gate_offset, fit.gate_scale, fit.gate_quadratic)
    def remaining(values):
        return values.sum() - values
    dot = (obs * template).sum(1)
    score = remaining(dot) / np.sqrt(remaining((obs**2).sum(1)) * remaining((template**2).sum(1)))
    return dict(index=i, score=candidate.score, gate=gate.tolist(), nu=nu.tolist(),
                omit=score.tolist(), calibration=asdict(fit))


def replay(cases, output):
    matcher = Matcher()
    rows = []
    for i, row, votes in cases:
        sample = generate(row)
        pair = matcher.rank(sample, method="probe", limit=2)
        search = matcher._physical
        refined = search.refine_tie(sample, pair, [NAMES[k] for k in votes])
        if refined is None:
            continue
        rows.append(dict(i=i, votes=votes, truth=row[2], seed=row[-1],
                         probe=NAMES.index(pair[0].name), result=NAMES.index(max(refined, key=lambda c: c.score).name),
                         before=[diagnose(search, sample, c) for c in pair],
                         after=[diagnose(search, sample, c) for c in refined]))
    output.write_text(json.dumps(rows, allow_nan=False))
    print(output, len(rows), "ties", sum(r["probe"] != r["truth"] for r in rows),
          "before", sum(r["result"] != r["truth"] for r in rows), "after")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--stress-weights", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    if args.original:
        replay(original(args.original), args.out/"original.json")
    if args.holdout:
        replay(holdout(args.holdout), args.out/"holdout.json")
    if args.stress_weights:
        replay(stress(args.stress_weights, args.out), args.out/"stress.json")
