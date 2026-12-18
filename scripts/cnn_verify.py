"""Audit a Sage run independently of the metrics and plotting code."""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from cnn_bench import BATCH, CENTER, EPOCHS, HALF, KEYS, SEEDS, SMOOTH, dataset, folds


def audit(out):
    import torch

    x, y, groups, parts, ids = dataset()
    assert len(set(ids)) == len(ids) == 5220
    hashes = {hashlib.sha256(a).digest() for a in x}
    if len(hashes) != len(ids):
        raise ValueError("Repeated FFT input")
    raw = defaultdict(dict)
    with (out / "pred.csv").open() as f:
        for row in csv.DictReader(f):
            key = int(row["fold"]), int(row["seed"]), row["method"]
            if row["id"] in raw[key]:
                raise ValueError("Repeated prediction")
            raw[key][row["id"]] = row

    checks, saturation = 0, {}
    for fold, held in enumerate([[], *folds(86)]):
        train = (parts == "train") & ~np.isin(groups, held)
        test = np.flatnonzero((parts == "new") & np.isin(groups, held) if fold else parts != "train")
        if fold:
            assert set(groups[train]).isdisjoint(groups[test])
            assert len(test) == 12 * len(held)
        for seed in SEEDS:
            values = {}
            for method in ["mean", "A/identity", "A/clamp", *["A/"+h for h in SMOOTH],
                           *["B/"+h for h in SMOOTH], "B/bce"]:
                rows = raw.pop((fold, seed, method))
                assert set(rows) == {ids[i] for i in test}
                ordered = [rows[ids[i]] for i in test]
                assert all(r["split"] == ("group" if fold else parts[i]) and int(r["group"]) == groups[i]
                           for i, r in zip(test, ordered, strict=True))
                np.testing.assert_array_equal([[float(r[k]) for k in KEYS] for r in ordered], y[test])
                p = np.array([[float(r["p_"+k]) for k in KEYS] for r in ordered])
                if not np.isfinite(p).all():
                    raise ValueError(method)
                values[method] = (p-CENTER)/HALF
                checks += len(rows)
                if method == "mean":
                    np.testing.assert_allclose(p, np.tile(y[train].mean(0), (len(test), 1)), atol=1e-6)
                elif method == "A/identity" or method.startswith("B/"):
                    head = method.split("/")[1]
                    state = torch.load(out / f"{fold}-{seed}-{head}.pt", weights_only=True,
                                       map_location="cpu")
                    batches = EPOCHS * ((int(train.sum())+BATCH-1)//BATCH)
                    steps = [int(v) for k, v in state.items() if k.endswith("num_batches_tracked")]
                    assert steps == [batches]*3
                    assert all(torch.isfinite(v).all() for v in state.values())
                    if not fold:
                        z = values[method][parts[test] == "new"]
                        saturation[f"{seed}/{method}"] = (abs(z) > .9999).mean(0).tolist()
            z = values["A/identity"]
            for head, expected in (("clamp", np.clip(z, -1, 1)), ("sigmoid", np.tanh(z/2)),
                                   ("tanh", np.tanh(z)), ("softsign", z/(1+abs(z))),
                                   ("probit", 2*ndtr(z)-1)):
                np.testing.assert_allclose(values["A/"+head], expected, atol=3e-7, rtol=0)
    assert not raw and checks == 76464
    result = dict(unique_inputs=len(hashes), checked_predictions=checks, near_limits_new=saturation)
    (out/"audit.json").write_text(json.dumps(result, indent=2))
    print("Audit passed", len(hashes), checks)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
