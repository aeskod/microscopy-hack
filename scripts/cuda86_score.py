"""Continuous errors, snapped contest scores, and paired differences."""
import json
from pathlib import Path
import sys

import numpy as np
from cascade_hunters.score import score
from scripts.cnn_bench import HALF, KEYS, SEEDS
from scripts.cuda86_data import table


def snap(pred, labels):
    delta = (pred[:, None, :]-labels[None, :, :]) / [.02, 1., .1]
    return np.argmin((delta**2).sum(axis=-1), axis=1)


def errors(delta):
    mae = abs(delta).mean(0)
    rmse = np.sqrt((delta**2).mean(0))
    return dict(nmae=100*np.mean(mae/(2*HALF)),
                **dict(zip(("mae_"+k for k in KEYS), mae, strict=True)),
                **dict(zip(("rmse_"+k for k in KEYS), rmse, strict=True)))


def metrics(pred, idx, labels, rows):
    truth = labels[[int(r["group"]) for r in rows]]
    submission = {r["id"]: dict(zip(KEYS, labels[i])) for r, i in zip(rows, idx, strict=True)}
    answers = {r["id"]: dict(level=r["level"], **dict(zip(KEYS, y))) for r, y in zip(rows, truth, strict=True)}
    assert len(submission) == len(answers) == len(rows)
    result = score(submission, answers)
    hits = {k: sum(round(v["n"]*v[k]) for level, v in result.items() if level != "overall")
            for k in ("exact", "near")}
    return dict(n=len(pred), **errors(pred-truth), **hits, score=result["overall"])


def summarize(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    for group, items in groups.items():
        assert sorted(i["seed"] for i in items) == sorted(SEEDS)
        result = dict(zip(keys, group))
        result["n"] = items[0]["n"]
        for k in items[0]:
            if k not in (*keys, "n", "seed"):
                values = [i[k] for i in items]
                result[k] = np.mean(values)
                result[k+"_sd"] = np.std(values, ddof=1)
        yield result


def main(out):
    run = json.loads((out / "training.json").read_text())
    labels = np.load(out / "labels.npy")
    rows = run["tests"]
    source = np.array([r["source"] for r in rows])
    common = np.isin([int(r["group"]) for r in rows], run["full"])
    splits = {"orig_common": (source == "original") & common, "cuda_common": (source == "gpu") & common,
              "orig86": source == "original", "orig_lost": (source == "original") & ~common,
              "dev": source == "dev", "dev_common": (source == "dev") & common,
              "dev_lost": (source == "dev") & ~common,
              "joint_ref": source == "reduced", "joint_cuda": source == "gpu"}
    predictions, results, changes, shifts = [], [], [], []
    for seed in SEEDS:
        outputs = {}
        for name in run["variants"]:
            pred = np.load(out / "nets" / f"{name}-{seed}.npy")
            idx = snap(pred, labels)
            assert len(pred) == len(rows)
            for r, p, i in zip(rows, pred, idx, strict=True):
                predictions.append(dict(model=name, seed=seed, **r, snapped=i,
                                        **dict(zip(("p_"+k for k in KEYS), p))))
            for split, mask in splits.items():
                if mask.any():
                    subset = [rows[i] for i in np.flatnonzero(mask)]
                    stats = metrics(pred[mask], idx[mask], labels, subset)
                    results.append(dict(model=name, seed=seed, split=split, **stats))
                    outputs[name, split] = pred[mask], idx[mask], stats
            for a, b in (("orig_common", "cuda_common"), ("joint_ref", "joint_cuda")):
                assert [rows[i]["id"] for i in np.flatnonzero(splits[a])] == [
                    rows[i]["id"] for i in np.flatnonzero(splits[b])]
                p, i, _ = outputs[name, a]
                q, j, _ = outputs[name, b]
                shifts.append(dict(model=name, seed=seed, split=a, n=len(p), changed=int((i != j).sum()),
                                   **errors(q-p)))
        for a, b in (("ref", "cuda"), ("matched86", "ref"), ("all86", "ref"),
                     ("all86", "cuda"), ("all86", "matched86"), ("joint_ref", "joint_cuda"),
                     ("all86", "joint_ref"), ("all86", "joint_cuda")):
            for split in splits:
                if (b, split) not in outputs:
                    continue
                p, i, before = outputs[a, split]
                q, j, after = outputs[b, split]
                changes.append(dict(comparison=b+"-"+a, seed=seed, split=split, n=len(p),
                                    changed=int((i != j).sum()), shift=errors(q-p)["nmae"],
                                    **{k: after[k]-before[k] for k in before if k != "n"}))
    table(out / "predictions.csv", predictions)
    table(out / "training.csv", run["runs"])
    for name, key, data in (("scores", "model", results), ("differences", "comparison", changes),
                            ("input_shift", "model", shifts)):
        table(out / (name+".csv"), data)
        table(out / (name+"_mean.csv"), list(summarize(data, (key, "split"))))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
