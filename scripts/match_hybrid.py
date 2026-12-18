"""Run Probe and the frozen six-model reranker on the local dev or test split."""
import argparse
import csv
import json
from pathlib import Path

import cascade_hunters as ch
import numpy as np
from cascade_hunters.io import data_dir
from cascade_hunters.score import score
from cascade_matcher import Matcher
from cascade_matcher.hybrid import choose

from cnn_bench import KEYS, spectrum
from hybrid_infer import GRID, predict
from match_submit import FIELDS, official_test_ids, validate_submission


def run(split, weights, out, *, refine_ties=False, top3=False):
    if top3:
        from cascade_matcher.top3 import refine_disagreement
    if out.resolve().is_relative_to(data_dir().resolve()):
        raise ValueError("Output must be outside the dataset")
    ids = official_test_ids() if split == "test" else ch.pseudo_ids("dev")
    samples = [ch.load_pseudo(i, split) for i in ids]
    if any(s["meta"]["id"] != i for i, s in zip(ids, samples, strict=True)):
        raise ValueError("Wrong sample order")
    votes, _ = predict(np.stack([spectrum(s) for s in samples]), weights)
    matcher = Matcher()
    names = [row["name"] for row in ch.theory_index()]
    rankings = []
    ties = {}
    disagreements = {}
    for j, sample in enumerate(samples):
        measured = {key: sample[key] for key in ("gate", "bias", "didv")}
        ranked = matcher.rank(measured, method="probe", limit=3 if top3 else 2)
        rankings.append([names.index(candidate.name) for candidate in ranked])
        vote_names = [names[k] for k in votes[:, j]]
        if refine_ties:
            refined = matcher._physical.refine_tie(measured, ranked[:2], vote_names)
            if refined is not None:
                ties[j] = names.index(max(refined, key=lambda c: c.score).name)
        if top3:
            candidates = refine_disagreement(matcher._physical, measured, ranked, vote_names)
            if candidates is not None:
                disagreements[j] = names.index(max(candidates, key=lambda c: c.score).name)
    top, runner, *extra = np.array(rankings).T
    selected = choose(top, runner, votes)
    out.mkdir(parents=True, exist_ok=False)
    summary = {"changed": [pid for pid, a, b in zip(ids, top, selected, strict=True) if a != b]}
    methods = {"probe": top, "hybrid5": selected}
    if refine_ties:
        corrected = selected.copy()
        for j, winner in ties.items():
            corrected[j] = winner
        methods["refined"] = corrected
        summary["ties"] = [ids[j] for j in ties]
        summary["tie_changes"] = [ids[j] for j in ties if corrected[j] != selected[j]]
    if top3:
        corrected = top.copy()
        for j, winner in disagreements.items():
            corrected[j] = winner
        methods["top3"] = corrected
        summary["disagreements"] = [ids[j] for j in disagreements]
        summary["top3_changes"] = [ids[j] for j in disagreements if corrected[j] != top[j]]
    for method, indices in methods.items():
        answers = {pid: dict(zip(KEYS, GRID[i])) for pid, i in zip(ids, indices, strict=True)}
        if split == "dev":
            summary[method] = score(answers, ch.dev_answers())
        else:
            path = out / f"{method}.csv"
            with path.open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(dict(id=pid, **row) for pid, row in answers.items())
            summary[method] = {"validated": validate_submission(path, ids)}
    finalists = {"third": extra[0]} if top3 else {}
    np.savez(out/"predictions.npz", ids=ids, runner=runner, votes=votes, **finalists, **methods)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (out/"report.json").write_text(report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--refine-ties", action="store_true", help="Also evaluate finer gate calibration on 3–3 ties")
    parser.add_argument("--top3", action="store_true", help="Refit three candidates when any network disagrees with Probe")
    args = parser.parse_args()
    run(args.split, args.weights, args.out, refine_ties=args.refine_ties, top3=args.top3)
