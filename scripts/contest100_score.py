"""Оценка после фиксации ответов. Единица статистического наблюдения — конкурс."""
import csv
import json
import sys
from collections import Counter
from itertools import combinations

import numpy as np
from cascade_hunters.score import score
from scipy.stats import beta

from cnn_bench import KEYS
from cnn_scale_data import require, sha
from contest100_cpu import OUT, NAMES, read
from contest100_predict import GRID


def interval(k, n):
    lo = beta.ppf(.025, k, n-k+1) if k else 0.
    hi = beta.ppf(.975, k+1, n-k) if k < n else 1.
    lower = beta.ppf(.05, k, n-k+1) if k else 0.
    return lo, hi, lower


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(n, only_probe=False):
    dest = OUT/(("probe_" if only_probe else "all_")+str(n))
    dest.mkdir(exist_ok=True)
    data = json.loads((OUT/"plan500.json").read_text())
    rows = [r for c in data["contests"][:n] for r in c["rows"]]
    levels, profiles = [np.array([r[j] for r in rows]) for j in (1,2)]
    actual = np.array([r[3] for r in rows])
    labels = [dict(zip(KEYS, v)) for v in GRID]
    answers = [dict(labels[i], level=l) for i,l in zip(actual,levels,strict=True)]
    weights = np.array([{"easy":1,"medium":2,"hard":3}[l] for l in levels])
    top = np.array([r[1] for r in read("probe", n)])
    preds = dict(probe=top)
    if not only_probe:
        path = OUT/"predictions.npz"
        require(json.loads((OUT/"inference.json").read_text())["predictions"] == sha(path), "predictions")
        with np.load(path, allow_pickle=False) as archive:
            preds = {k:archive[k][:n*240] for k in archive.files}
        require(len(preds) == 9 and np.array_equal(preds["probe"], top), "probe consistency")
    groups = {kind:arr for kind,arr in [("level",levels), ("profile",profiles),
              ("level_profile",np.array([r[1]+"/"+r[2] for r in rows])),
              ("triple",np.array(NAMES)[actual])]}
    contest, summary, parts, hist, pairs, failures, confusions = [], [], [], [], [], [], []
    masks = {}
    for key, indices in preds.items():
        require(indices.shape == actual.shape and ((indices>=0)&(indices<86)).all(), key)
        diff = abs(GRID[indices]-GRID[actual])
        exact = actual == indices
        near = (diff[:,0]<=.021) & (diff[:,1]<=1.0001) & (diff[:,2]<1e-6)
        masks[key] = (~exact, ~near)
        scores = []
        for c in range(n):
            block = slice(c*240,(c+1)*240)
            off = score(dict(enumerate(labels[i] for i in indices[block])),
                        dict(enumerate(answers[block])))
            points = off.pop("overall")*100
            scores.append(points)
            require(abs(points-100*(weights[block] @ near[block])/480) < 1e-10, "score")
            for metric, hits in [("exact",exact),("near",near)]:
                require(hits[block].sum() == sum(round(row[metric]*80) for row in off.values()), metric)
            contest.append(dict(method=key, contest=c+1, exact_errors=240-exact[block].sum(),
                                near_errors=240-near[block].sum(), score=points))
        record = dict(method=key, n=n, mean=np.mean(scores), worst=min(scores),
                      worst_contest=int(np.argmin(scores))+1, best=max(scores))
        for metric, hits in [("exact",exact),("near",near)]:
            errors = (~hits).reshape(n,240).sum(1)
            perfect = int((errors==0).sum())
            lo, hi, lower = interval(perfect,n)
            record.update({metric+"_perfect":perfect, metric+"_lo":lo, metric+"_hi":hi,
                           metric+"_lower95":lower, metric+"_rate":hits.mean(),
                           metric+"_errors":errors.sum(), metric+"_max":errors.max(),
                           metric+"_avg":errors.mean()})
            for k, v in sorted(Counter(errors).items()):
                hist.append(dict(method=key, metric=metric, errors=k, contests=v))
        summary.append(record)
        for kind, group in groups.items():
            for name in np.unique(group):
                m = group == name
                parts.append(dict(method=key, kind=kind, group=name, n=m.sum(),
                                  exact_errors=(~exact[m]).sum(), near_errors=(~near[m]).sum(),
                                  exact=exact[m].mean(), near=near[m].mean()))
        for (i,j), count in Counter(zip(actual[~exact], indices[~exact])).most_common():
            confusions.append(dict(method=key, truth=NAMES[i], prediction=NAMES[j], n=count))
        for i in np.flatnonzero(~exact):
            failures.append(dict(method=key, contest=i//240+1, position=i%240+1, level=levels[i],
                         profile=profiles[i], truth=NAMES[actual[i]], prediction=NAMES[indices[i]],
                         near=int(near[i])))
        print(key, record["exact_perfect"], record["near_perfect"], record["mean"], record["worst"],
              record["exact_errors"], record["near_errors"], flush=True)
    for a,b in combinations(preds,2):
        for j,metric in enumerate(("exact","near")):
            left,right = masks[a][j],masks[b][j]
            pairs.append(dict(a=a,b=b,metric=metric,both=(left&right).sum(),
                       a_only=(left&~right).sum(),b_only=(right&~left).sum(),
                       same_wrong=(left&right&(preds[a]==preds[b])).sum(),
                       both_failed_contests=(left.reshape(n,240).any(1)&right.reshape(n,240).any(1)).sum()))
    for name, items in dict(summary=summary, contests=contest, groups=parts, histogram=hist,
                             overlap=pairs, errors=failures, confusions=confusions).items():
        if items:
            table(dest/f"{name}.csv", items)


if __name__ == "__main__":
    evaluate(int(sys.argv[1]), "probe" in sys.argv)
