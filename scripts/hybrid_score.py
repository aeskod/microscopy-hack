"""Score frozen blind predictions with the organizers' function, one contest at a time."""
import argparse
import json
from pathlib import Path

import numpy as np
from cascade_hunters.score import score
from cascade_matcher.hybrid import choose
from cnn_bench import KEYS
from contest100_cpu import NAMES, OUT, freeze, require, sha
from contest100_predict import GRID


def evaluate(prediction, truth, levels, probe):
    labels = [dict(zip(KEYS, row)) for row in GRID]
    points = []
    near_errors = 0
    for start in range(0, len(truth), 240):
        block = range(start, start+240)
        results = score({i: labels[prediction[i]] for i in block},
                        {i: dict(labels[truth[i]], level=levels[i]) for i in block})
        points.append(100 * results.pop("overall"))
        near_errors += sum(round(m["n"] * (1-m["near"])) for m in results.values())
    errors = prediction != truth
    return dict(errors=int(errors.sum()), outside=near_errors,
                perfect=int((~errors.reshape(-1, 240).any(1)).sum()),
                full_score=points.count(100.), worst=min(points), mean=float(np.mean(points)),
                corrected=int(((probe != truth) & ~errors).sum()),
                spoiled=int(((probe == truth) & errors).sum()))


def main(directory):
    data = json.loads((directory/"holdout.json").read_text())
    require(data["names"] == NAMES and len(data["contests"]) == 500, "plan")
    require(sha(Path("src/cascade_matcher/hybrid.py")) == data["rule_sha256"], "rule changed")
    raw = [row for contest in data["contests"] for row in contest["rows"]]
    truth = np.array([row[3] for row in raw])
    levels = [row[1] for row in raw]
    path = directory/"predictions.npz"
    require(sha(path) == json.loads((directory/"verification.json").read_text())["predictions"], "digest")
    with np.load(path, allow_pickle=False) as archive:
        predictions = dict(archive)
    top, runner, votes = (predictions[key] for key in ("probe", "runner", "votes"))
    require(np.array_equal(choose(top, runner, votes), predictions["hybrid5"]), "rule mismatch")
    summary = {key: evaluate(predictions[key], truth, levels, top)
               for key in ("probe", "legacy", "ensemble", "hybrid5")}
    summary["missed_by_both_candidates"] = int(((truth != top) & (truth != runner)).sum())
    print(json.dumps(summary, indent=2))
    freeze(directory/"summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    main(parser.parse_args().directory)
