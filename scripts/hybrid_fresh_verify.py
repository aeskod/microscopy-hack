"""Confirm borderline Probe rankings and apply the pre-existing 3–3 rule."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from cascade_matcher import Matcher
from cascade_matcher.hybrid import choose
from cnn_bench import spectrum
from contest100_cpu import CACHE, OUT, NAMES, freeze, require, sha
from contest100_predict import combine
from hybrid_fresh_data import BLOCK, COUNT
from hybrid_fresh_gpu import wait_for
from hybrid_ties import generate


def init():
    global matcher
    matcher = Matcher()


def recheck(job):
    i, row, digest, votes = job
    # The generator alone receives the plan row. Scoring sees only measured arrays.
    sample = generate(row)
    image = np.ascontiguousarray(spectrum(sample))
    require(hashlib.sha256(image).digest() == digest, "replay mismatch")
    pair = matcher.rank(sample, method="probe", limit=2)
    refined = matcher._physical.refine_tie(sample, pair, [NAMES[k] for k in votes])
    after = None if refined is None else [float(c.score) for c in refined]
    return dict(i=i, pair=[NAMES.index(c.name) for c in pair],
                before=[float(c.score) for c in pair], after=after)


def main():
    data = json.loads((OUT/"holdout.json").read_text())
    for file, digest in data["sources"].items():
        require(sha(Path(file)) == digest, file)
    rows = [r[1:] for c in data["contests"] for r in c["rows"]]
    require(len(rows) == COUNT, "sample count")
    sample = np.random.default_rng(2026121804).choice(COUNT, 480, replace=False)
    checked = np.zeros(COUNT, dtype=bool)
    checked[sample] = True
    scores = np.empty((COUNT, len(NAMES)))
    votes = np.empty((6, COUNT), dtype=np.int16)
    probs = np.empty_like(scores)
    checks = []
    with ProcessPoolExecutor(8, initializer=init) as pool:
        for j in range(COUNT//BLOCK):
            start = j*BLOCK
            sl = slice(start, start+BLOCK)
            path = CACHE/f"pred{j}.npz"
            wait_for(path)
            with np.load(path) as batch:
                scores[sl] = batch["scores"]
                votes[:, sl] = batch["votes"]
                probs[sl] = batch["probs"]
            rank = np.argsort(-scores[sl], axis=1, kind="stable")[:, :3]
            a, b, c = np.take_along_axis(scores[sl], rank, axis=1).T
            v = votes[:, sl]
            top_support = (v == rank[:, 0]).sum(0)
            runner_support = (v == rank[:, 1]).sum(0)
            checked[sl] |= ((a-b < .00001) | (b-c < .00001) | (np.abs(a-b-.001) < .00001)
                            | (top_support <= 1) | ((top_support == 3) & (runner_support == 3)))
            digests = np.load(OUT/f"hash{j}.npy")
            jobs = [(start+k, rows[start+k], bytes(digests[k]), v[:, k].tolist())
                    for k in np.flatnonzero(checked[sl]).tolist()]
            checks.extend(pool.map(recheck, jobs))
            print("CPU", start+BLOCK, "checks", len(checks), flush=True)
    wait_for(OUT/"audit.json")
    freeze(OUT/"cpu.json", checks)
    top, runner = np.argsort(-scores, axis=1, kind="stable")[:, :2].T
    gap = scores[np.arange(COUNT), top]-scores[np.arange(COUNT), runner]
    ids = np.array([r["i"] for r in checks])
    require(np.array_equal(ids, np.flatnonzero(checked)), "CPU coverage")
    a, b = np.array([r["pair"] for r in checks]).T
    s, t = np.array([r["before"] for r in checks]).T
    delta = max(abs(scores[ids, top[ids]] - s).max(), abs(scores[ids, runner[ids]] - t).max())
    audit = dict(n=len(ids), first=int(sum(top[ids]!=a)), second=int(sum(runner[ids]!=b)),
                 max_score_error=float(delta), random_checks=len(sample))
    require(delta < 1.e-5, "GPU discrepancy")
    top[ids], runner[ids], gap[ids] = a, b, s-t
    ensemble, legacy = combine(votes, probs, top, runner, gap)
    selected = choose(top, runner, votes)
    refined = selected.copy()
    ties = [r for r in checks if r["after"] is not None]
    tied = ((votes == top).sum(0) == 3) & ((votes == runner).sum(0) == 3)
    require([r["i"] for r in ties] == np.flatnonzero(tied).tolist(), "unverified ties")
    for r in ties:
        refined[r["i"]] = r["pair"][int(np.argmax(r["after"]))]
    require(checked[(selected != top) | (refined != top)].all(), "unverified switch")
    path = OUT/"predictions.npz"
    np.savez_compressed(path, probe=top, runner=runner, votes=votes, gap=gap, ensemble=ensemble,
                        legacy=legacy, hybrid5=selected, refined=refined)
    ties_sha256 = freeze(OUT/"ties.json", ties)
    freeze(OUT/"verification.json", dict(**audit, predictions=sha(path), ties_sha256=ties_sha256))
    print(audit, "ties", len(ties))


if __name__ == "__main__":
    main()
