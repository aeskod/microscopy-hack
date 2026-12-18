"""Recheck close GPU rankings, run three gate refits per disagreement and lock predictions."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np

from cascade_matcher import Matcher
from cascade_matcher.hybrid import choose
from cascade_matcher.physical import PhysicalSearch, SHIFT_MAX
from cascade_matcher.top3 import refine_disagreement
from cnn_bench import spectrum
from contest100_cpu import CACHE, OUT, NAMES, freeze, require, sha
from contest100_predict import combine
from hybrid_fresh_data import BLOCK, COUNT
from hybrid_fresh_gpu import wait_for
from hybrid_ties import generate


def init():
    global matcher
    matcher = Matcher()
    matcher._physical = PhysicalSearch(matcher)
    require(list(matcher.names) == NAMES, "grid")


def shortlist(search, indices):
    """Reuse the same physical templates, with columns restricted to GPU finalists."""
    small = copy(search)
    small.matcher = copy(search.matcher)
    small.matcher.names = tuple(search.matcher.names[i] for i in indices)
    small.supports = search.supports[indices]
    small.cascades = [search.cascades[i] for i in indices]
    small.template_sets = {}
    for warmth in (0., 1., 2.):
        key = warmth, False, SHIFT_MAX
        matrix, power = search._bank(*key)
        bank = matrix.reshape(len(matrix), len(search.cascades), -1)
        subset = np.ascontiguousarray(bank[:, indices].reshape(len(matrix), -1))
        small.template_sets[key] = subset, power[indices]
    return small


def recheck(job):
    i, row, digest, votes, ids, full = job
    sample = generate(row)
    image = np.ascontiguousarray(spectrum(sample))
    require(hashlib.sha256(image).digest() == digest, "replay mismatch")
    if full:
        triple = matcher.rank(sample, method="probe", limit=3)
        search = matcher._physical
    else:
        search = shortlist(matcher._physical, ids)
        triple = sorted(search.rank(sample, "probe"), key=lambda c: -c.score)
    names = [NAMES[k] for k in votes]
    refined = refine_disagreement(search, sample, triple, names)
    return dict(i=i, candidates=[NAMES.index(c.name) for c in triple],
                before=[float(c.score) for c in triple], full=full,
                after=None if refined is None else [float(c.score) for c in refined])


def main():
    data = json.loads((OUT/"holdout.json").read_text())
    require(data["start"] == 2000, "wrong series")
    for file, digest in data["sources"].items():
        require(sha(Path(file)) == digest, file)
    rows = [r[1:] for c in data["contests"] for r in c["rows"]]
    require(len(rows) == COUNT, "sample count")
    random_checks = np.random.default_rng(2026121805).choice(COUNT, 480, replace=False)
    full = np.zeros(COUNT, dtype=bool)
    full[random_checks] = True
    scores = np.empty((COUNT, len(NAMES)))
    votes = np.empty((6, COUNT), dtype=np.int16)
    probs = np.empty_like(scores)
    checks = []
    with ProcessPoolExecutor(13, initializer=init) as pool:
        for j in range(COUNT//BLOCK):
            start = j*BLOCK
            sl = slice(start, start+BLOCK)
            path = CACHE/f"pred{j}.npz"
            wait_for(path)
            with np.load(path) as batch:
                scores[sl] = batch["scores"]
                votes[:, sl] = batch["votes"]
                probs[sl] = batch["probs"]
            rank = np.argsort(-scores[sl], axis=1, kind="stable")[:, :4]
            a, b, c, d = np.take_along_axis(scores[sl], rank, axis=1).T
            v = votes[:, sl]
            full[sl] |= ((a-b < .00001) | (b-c < .00001) | (c-d < .00001)
                         | (np.abs(a-b-.001) < .00001) | ((v == rank[:, 0]).sum(0) <= 1))
            need = full[sl] | (v != rank[:, 0]).any(0)
            digests = np.load(OUT/f"hash{j}.npy")
            jobs = [(start+k, rows[start+k], bytes(digests[k]), v[:, k].tolist(),
                     rank[k, :3].tolist(), bool(full[start+k])) for k in np.flatnonzero(need).tolist()]
            checkpoint = OUT/f"cpu{j}.json"
            if checkpoint.is_file():
                block = json.loads(checkpoint.read_text())
                require([r["i"] for r in block] == [x[0] for x in jobs], "block mismatch")
            else:
                block = list(pool.map(recheck, jobs, chunksize=3))
                freeze(checkpoint, block)
            checks.extend(block)
            print("CPU", start+BLOCK, "checks", len(checks), flush=True)
    wait_for(OUT/"audit.json")
    rank = np.argsort(-scores, axis=1, kind="stable")[:, :3].copy()
    gap = scores[np.arange(COUNT), rank[:, 0]] - scores[np.arange(COUNT), rank[:, 1]]
    ids = np.array([r["i"] for r in checks])
    candidates = np.array([r["candidates"] for r in checks])
    evaluated = np.array([r["before"] for r in checks])
    delta = np.abs(scores[ids[:, None], rank[ids]]-evaluated).max()
    audit = dict(n=len(ids), full=int(full.sum()), random_checks=len(random_checks),
                 differences=(rank[ids] != candidates).sum(0).tolist(), max_score_error=float(delta))
    require(delta < 1.e-5, "GPU discrepancy")
    rank[ids] = candidates
    gap[ids] = evaluated[:, 0]-evaluated[:, 1]
    top, runner, third = rank.T
    ensemble, legacy = combine(votes, probs, top, runner, gap)
    selected = choose(top, runner, votes)
    refined, top3 = selected.copy(), top.copy()
    changed = [r for r in checks if r["after"] is not None]
    require([r["i"] for r in changed] == np.flatnonzero((votes != top).any(0)).tolist(), "coverage")
    ties = []
    for r in changed:
        i = r["i"]
        top3[i] = r["candidates"][int(np.argmax(r["after"]))]
        if (votes[:, i] == top[i]).sum() == (votes[:, i] == runner[i]).sum() == 3:
            ties.append(dict(i=i, pair=r["candidates"][:2], before=r["before"][:2], after=r["after"][:2]))
            refined[i] = r["candidates"][int(np.argmax(r["after"][:2]))]
    path = OUT/"predictions.npz"
    np.savez_compressed(path, probe=top, runner=runner, third=third, votes=votes, gap=gap,
                        ensemble=ensemble, legacy=legacy, hybrid5=selected, refined=refined, top3=top3)
    freeze(OUT/"verification.json", dict(**audit, predictions=sha(path),
           top3_sha256=freeze(OUT/"top3.json", changed), ties_sha256=freeze(OUT/"ties.json", ties)))
    print(audit, "disagreements", len(changed))


if __name__ == "__main__":
    main()
