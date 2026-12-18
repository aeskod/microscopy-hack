"""Оценка готовых срезов. Ни одна метрика не влияет на обучение."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from cascade_hunters.score import score
from scipy.special import expit

from cnn_bench import BATCH, CENTER, EPOCHS, HALF, KEYS, SEEDS
from cnn_scale_data import REPS, require
from cnn_scale_train import CUTS, HEADS

STEPS = np.array([.02, 1., .1])


def decode(raw, grid, head):
    if head == "ce":
        return {"argmax": grid[raw.argmax(1)]}
    p = (2*expit(raw.astype(float))-1)*HALF+CENTER
    distance = ((p[:, None]-grid[None])/STEPS)**2
    return {"continuous": p, "nearest": grid[distance.sum(2).argmin(1)]}


def evaluate(y, p, levels, discrete):
    err = p-y
    result = dict(range_mae=100*(abs(err)/(2*HALF)).mean())
    for name, values in (("mae", abs(err).mean(0)), ("rmse", np.sqrt((err**2).mean(0))),
                         ("bias", err.mean(0))):
        result.update({f"{name}_{k}": v for k, v in zip(KEYS, values, strict=True)})
    if discrete:
        answers = {i: dict(zip(KEYS, row), level=levels[i]) for i, row in enumerate(y)}
        submission = {i: dict(zip(KEYS, row)) for i, row in enumerate(p)}
        scores = score(submission, answers)
        result["weighted"] = 100*scores.pop("overall")
        for metric in ("exact", "near"):
            result[metric] = sum(round(r["n"]*r[metric]) for r in scores.values())
            result[metric+"_pct"] = 100*result[metric]/len(y)
    return result


def table(path, rows):
    with path.open("w", newline="") as file:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()})


def summarize(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    for key, group in groups.items():
        require(sorted(r["seed"] for r in group) == sorted(SEEDS), "seed coverage")
        result = dict(zip(fields, key))
        for col in group[0]:
            if col in fields or col == "seed":
                continue
            values = [r[col] for r in group]
            result[col] = np.mean(values)
            result[col+"_sd"] = np.std(values, ddof=1)
        yield result


def metrics(out, stages="ABC"):
    data = np.load(out / "validation.npz", allow_pickle=False)
    grid = data["grid"]
    truth = grid[data["group"]]
    rows, timing = [], []
    for stage in stages:
        n = REPS[stage][1]*1032
        end = EPOCHS*((n+BATCH-1)//BATCH)
        for seed in SEEDS:
            for head in HEADS:
                directory = out / f"{stage}-{seed}-{head}"
                require((directory / "done.json").exists(), str(directory))
                for step in [s for s in CUTS if s <= end]:
                    raw = np.load(directory / f"{step}.npy", allow_pickle=False)
                    require(raw.shape == (len(truth), 3 if head == "bce" else 86)
                            and np.isfinite(raw).all(), "raw output")
                    stats = json.loads((directory / f"{step}.json").read_text())
                    require((stats["n"], stats["seed"], stats["head"], stats["step"]) ==
                            (n, seed, head, step), "run id")
                    info = dict(stage=stage, n=n, step=step, final=int(step == end), seed=seed,
                                head=head, seen=stats["seen"])
                    timing.append(dict(**info, train_s=stats["train_s"], infer_s=stats["infer_s"],
                                       examples_s=stats["examples_s"], peak_gib=stats["peak_bytes"]/2**30))
                    pred = decode(raw, grid, head)
                    np.savez(directory / f"{step}-pred.npz", **pred)
                    for mode, p in pred.items():
                        for split in ("dev", "holdout"):
                            choose = data["split"] == split
                            result = evaluate(truth[choose], p[choose], data["levels"][choose],
                                              mode != "continuous")
                            rows.append(dict(**info, split=split, mode=mode, **result))
    common = ["stage", "n", "step", "final", "head", "seen"]
    table(out / "cnn_scale_seeds.csv", rows)
    table(out / "cnn_scale_times.csv", timing)
    table(out / "cnn_scale_summary.csv", list(summarize(rows, common+["split", "mode"])))
    table(out / "cnn_scale_speed.csv", list(summarize(timing, common)))


if __name__ == "__main__":
    metrics(Path(sys.argv[1]), *sys.argv[2:])
