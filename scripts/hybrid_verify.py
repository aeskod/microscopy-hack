"""Verify close calls and all model overrides with the original CPU Probe."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from cascade_matcher.hybrid import choose
from contest100_cpu import CACHE, OUT, freeze, init, probe, read, require, sha
from contest100_predict import combine


def main():
    n = 120000
    scores = np.full((n, 86), np.nan)
    for j, _ in enumerate(json.loads((OUT/"groups.json").read_text())):
        with np.load(CACHE/f"scores{j}.npz") as block:
            scores[block["ids"]] = block["scores"]
    require(np.isfinite(scores).all(), "coverage")
    require(sha(CACHE/"votes.npz") == json.loads((OUT/"models.json").read_text())["votes"], "votes")
    with np.load(CACHE/"votes.npz") as models:
        votes, probs = models["votes"], models["probs"]
    ranked = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    row = np.arange(n)
    top, runner, third = ranked.T
    gap = scores[row, top] - scores[row, runner]
    gap2 = scores[row, runner] - scores[row, third]
    # Recheck any credible change to either decision, plus a random sample.
    mask = ((gap < .0001) | (abs(gap-.001) < .0001) | (gap2 < .0001)
            | (np.sum(votes == top, axis=0) <= 1))
    mask[np.random.default_rng(20261218).choice(n, 240, replace=False)] = True
    ids = np.flatnonzero(mask)
    jobs = read("gen", 500)
    print("cpu rechecks", len(ids), flush=True)
    with ProcessPoolExecutor(12, initializer=init) as pool:
        checks = [r[:5] for r in pool.map(probe, [jobs[i] for i in ids], chunksize=4)]
    freeze(OUT/"cpu.json", checks)
    a, b = np.array([r[1:3] for r in checks]).T
    s, t = np.array([r[3:] for r in checks]).T
    delta = max(abs(scores[ids, top[ids]] - s).max(), abs(scores[ids, runner[ids]] - t).max())
    audit = dict(n=len(ids), first=int(sum(top[ids]!=a)), second=int(sum(runner[ids]!=b)),
                 max_score_error=float(delta))
    print(audit, flush=True)
    require(delta < 1.e-5, "GPU discrepancy")
    top[ids], runner[ids], gap[ids] = a, b, s-t
    ensemble, legacy = combine(votes, probs, top, runner, gap)
    selected = choose(top, runner, votes)
    require(np.all(mask[selected != top]), "unverified switch")
    path = OUT/"predictions.npz"
    np.savez_compressed(path, probe=top, runner=runner, votes=votes, gap=gap, ensemble=ensemble,
                        legacy=legacy, hybrid5=selected)
    freeze(OUT/"verification.json", dict(**audit, predictions=sha(path)))


if __name__ == "__main__":
    main()
