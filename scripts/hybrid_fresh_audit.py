"""Independent audit of locked predictions for contests 1001–2000 or 2001–3000."""
import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from cascade_hunters.score import score

from cnn_bench import KEYS
from contest100_cpu import LEVELS, NAMES, PROFILES, freeze, plan, require, sha
from contest100_predict import GRID

COUNT = 1000
SIZE = 240
METHODS = ("probe", "ensemble", "legacy", "hybrid5", "refined")


def check_plan(path, *, expected_start=None):
    data = json.loads(path.read_text())
    start = data.get("start", COUNT)
    require(start in (COUNT, 2 * COUNT) and
            (expected_start is None or start == expected_start), "unexpected contest range")
    root = Path(__file__).resolve().parents[1]
    sources = ["src/cascade_matcher/hybrid.py", "src/cascade_matcher/physical.py"]
    if start == 2 * COUNT:
        sources.append("src/cascade_matcher/top3.py")
    for source in sources:
        require(sha(root/source) == data["sources"][source], f"source changed: {source}")
    generated = plan(start + COUNT)
    contests = data["contests"]
    require(data["root"] == generated["root"] and data["names"] == NAMES, "root/grid")
    require(contests == generated["contests"][start:], "wrong contests or order")
    seeds = {r[4] for c in generated["contests"] for r in c["rows"]}
    require(len(seeds) == (start + COUNT) * SIZE, "repeated measurement seed")
    balance = {(level, profile): 20 for level in LEVELS for profile in PROFILES}
    for c in contests:
        require(len({r[0] for r in c["rows"]}) == SIZE, "contest IDs")
        require(Counter((r[1], r[2]) for r in c["rows"]) == balance, "level/profile balance")
    return [r for c in contests for r in c["rows"]]


def check_top3(directory, verification, pred):
    path = directory/"top3.json"
    if "top3_sha256" in verification:
        require(sha(path) == verification["top3_sha256"], "top3 digest")
    records = json.loads(path.read_text())
    a, b, c = pred["probe"], pred["runner"], pred["third"]
    require(np.all((a != c) & (b != c)), "repeated top3 candidate")
    disagreements = np.any(pred["votes"] != a, axis=0)
    require(sorted(r["i"] for r in records) == np.flatnonzero(disagreements).tolist(),
            "top3 disagreement coverage")
    rebuilt = a.copy()
    for r in records:
        i = r["i"]
        candidates = [a[i], b[i], c[i]]
        require(r["candidates"] == candidates, f"top3 candidate order {i}")
        scores = np.array([r["before"], r["after"]], dtype=float)
        require(scores.shape == (2, 3) and np.isfinite(scores).all(), f"top3 scores {i}")
        before, after = scores
        require(np.all(np.diff(before) <= 0) and abs(before[0]-before[1]-pred["gap"][i]) < 1e-5,
                f"top3 Probe scores {i}")
        require(np.all(after >= before), f"lost original top3 calibration {i}")
        rebuilt[i] = candidates[np.argmax(after)]
    require(np.array_equal(pred["top3"], rebuilt), "top3 rule")


def check_predictions(directory):
    """Rebuild the decisions using model outputs only, before opening the answers."""
    verification = json.loads((directory/"verification.json").read_text())
    path = directory/"predictions.npz"
    require(sha(path) == verification["predictions"], "predictions digest")
    with np.load(path, allow_pickle=False) as saved:
        pred = dict(saved)
    n = COUNT * SIZE
    require(("third" in pred) == ("top3" in pred), "incomplete top3 predictions")
    extra = ("third", "top3") if "top3" in pred else ()
    for key in (*METHODS, "runner", "votes", *extra):
        x = pred[key]
        require(x.shape == ((6, n) if key == "votes" else (n,)), f"{key} shape")
        require(x.dtype.kind in "iu" and x.min() >= 0 and x.max() < len(GRID), f"{key} index")
    a, b, gap = pred["probe"], pred["runner"], pred["gap"]
    require(np.all(a != b) and gap.shape == (n,) and np.isfinite(gap).all() and
            np.all(gap >= 0), "invalid Probe ranking")
    votes = pred["votes"]
    support_best = (votes == pred["ensemble"]).sum(0)
    for vote in votes:
        require(np.all((votes == vote).sum(0) <= support_best), "ensemble vote count")
    legacy = (gap < .001) & (pred["ensemble"] == b) & (votes[3:] == b).all(0)
    require(np.array_equal(pred["legacy"], np.where(legacy, b, a)), "legacy rule")
    support = (votes == b).sum(0)
    rebuilt = np.where(support >= 5, b, a)
    require(np.array_equal(pred["hybrid5"], rebuilt), "five-vote rule")
    tied = (support == 3) & ((votes == a).sum(0) == 3)
    log_path = directory/"ties.json"
    if "ties_sha256" in verification:
        require(sha(log_path) == verification["ties_sha256"], "tie digest")
    logs = json.loads(log_path.read_text())
    require(sorted(r["i"] for r in logs) == np.flatnonzero(tied).tolist(), "tie coverage")
    for r in logs:
        i = r["i"]
        if "pair" in r:
            require(r["pair"] == [a[i], b[i]], f"tie candidate order {i}")
        scores = np.array([r["before"], r["after"]], dtype=float)
        require(scores.shape == (2, 2) and np.isfinite(scores).all(), f"tie scores {i}")
        before, after = scores
        require(abs(before[0] - before[1] - gap[i]) < 1e-5, f"tie gap {i}")
        require(np.all(after >= before), f"lost original calibration {i}")
        if after[1] > after[0]:
            rebuilt[i] = b[i]
    require(np.array_equal(pred["refined"], rebuilt), "tie rule")
    if "top3" in pred:
        check_top3(directory, verification, pred)
    return pred, tied


def export(path, header, rows):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    if path.exists():
        require(path.read_text() == stream.getvalue(), f"changed report {path}")
    else:
        with path.open("x", newline="") as output:
            output.write(stream.getvalue())


def main(directory):
    pred, tied = check_predictions(directory)
    methods = (*METHODS, "top3") if "top3" in pred else METHODS
    start = 2 * COUNT if "top3" in pred else COUNT
    rows = check_plan(directory/"holdout.json", expected_start=start)
    truth = np.array([r[3] for r in rows])
    labels = [dict(zip(KEYS, triple)) for triple in GRID]
    levels = np.array([r[1] for r in rows])
    weights = np.array([{"easy": 1, "medium": 2, "hard": 3}[x] for x in levels])
    summary, contests, errors = {}, [], []
    error_fields = ["contest", "position", "id", "level", "profile", "seed",
                    "truth", "predicted", "outside", "tie"]
    if "top3" in pred:
        error_fields += ["first", "second", "third", "refined", "votes_first",
                         "votes_second", "votes_third", "votes_truth", "disagreement"]
    for key in methods:
        indices = pred[key]
        wrong = indices != truth
        dt, de, dw = np.abs(GRID[indices] - GRID[truth]).T
        outside = (dt > .021) | (de > 1.0001) | (dw >= 1e-6)
        points = []
        for j in range(COUNT):
            sl = slice(j * SIZE, (j + 1) * SIZE)
            official = score(dict(enumerate(labels[k] for k in indices[sl])),
                             {i: dict(labels[k], level=l) for i, (k, l)
                              in enumerate(zip(truth[sl], levels[sl], strict=True))})
            value = official.pop("overall") * 100
            require(abs(value - 100 * (1 - weights[sl] @ outside[sl] / 480)) < 1e-10, "points")
            for metric, misses in (("exact", wrong), ("near", outside)):
                hits = sum(round(x["n"] * x[metric]) for x in official.values())
                require(hits == SIZE - misses[sl].sum(), f"{key} {metric} {j}")
            points.append(value)
            contests.append((start+j+1, key, wrong[sl].sum(), outside[sl].sum(), value))
        summary[key] = dict(errors=int(wrong.sum()), outside=int(outside.sum()),
                            perfect=int((~wrong.reshape(COUNT, SIZE).any(1)).sum()),
                            full_score=points.count(100.), worst=min(points), mean=float(np.mean(points)),
                            corrected=int(((pred["probe"] != truth) & ~wrong).sum()),
                            spoiled=int(((pred["probe"] == truth) & wrong).sum()))
        if key == methods[-1]:
            for i in np.flatnonzero(wrong):
                pid, level, profile, label, seed = rows[i]
                error = [start + i//SIZE + 1, i%SIZE + 1, f"pe_{pid:04}", level, profile, seed,
                         NAMES[label], NAMES[indices[i]], bool(outside[i]), bool(tied[i])]
                if "top3" in pred:
                    candidates = [pred[k][i] for k in ("probe", "runner", "third")]
                    votes = pred["votes"][:, i]
                    error.extend(NAMES[k] for k in (*candidates, pred["refined"][i]))
                    error.extend((votes == k).sum() for k in (*candidates, label))
                    error.append(bool(np.any(votes != candidates[0])))
                errors.append(error)
    old, new = pred["hybrid5"], pred["refined"]
    summary["ties"] = dict(n=int(tied.sum()), changed=int((old != new).sum()),
                           corrected=int(((old != truth) & (new == truth)).sum()),
                           spoiled=int(((old == truth) & (new != truth)).sum()),
                           remaining_errors=int((tied & (new != truth)).sum()))
    summary["missed_by_both_candidates"] = int(((truth != pred["probe"]) & (truth != pred["runner"])).sum())
    if "top3" in pred:
        a, b, c = pred["probe"], pred["runner"], pred["third"]
        old, new = pred["refined"], pred["top3"]
        summary["disagreements"] = dict(
            n=int(np.any(pred["votes"] != a, axis=0).sum()),
            changed=int((new != a).sum()),
            corrected=int(((old != truth) & (new == truth)).sum()),
            spoiled=int(((old == truth) & (new != truth)).sum()),
            missed_by_three=int(((truth != a) & (truth != b) & (truth != c)).sum()),
            third_chosen=int((new == c).sum()),
        )
    export(directory/"contests.csv", ["contest", "method", "exact_errors", "near_errors", "score"], contests)
    export(directory/"errors.csv", error_fields, errors)
    freeze(directory/"summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    main(parser.parse_args().directory)
