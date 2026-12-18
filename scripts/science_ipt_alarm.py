"""Test conditional refinement across angles and at an independent physical temperature."""
import argparse
import csv
from pathlib import Path

import numpy as np

from cascade_science.refinement import budget_threshold, train
from science_ipt_runs import digest, prepare, json_dump
from science_ipt_weights import write_csv

QUALITY = "fmass bmass wb nb wf fn bmax bsharp ssharp ratio residual iterations".split()
FIELDS = QUALITY+"margin nf mc midpoint".split()
GROUPS = dict(quality=QUALITY, fields=FIELDS, tree=FIELDS+["nu"])
SIMPLE = "bmass fmass ratio wb wf nb bsharp ssharp".split()


def fit(features, y, mask, test, out, stage):
    output = {}
    for name in SIMPLE:
        values = features[name]
        cutoff = budget_threshold(values[mask])
        output[name] = values[test] > cutoff
        out[stage][name] = dict(cutoff=cutoff)
    for name, fields in GROUPS.items():
        x = np.stack([features[f] for f in fields], axis=1)
        model = train(x[mask], y[mask])
        cutoff = budget_threshold(model.risk(x[mask]))
        output[name] = model.risk(x[test]) > cutoff
        out[stage][name] = dict(cutoff=cutoff, fields=fields, model=model.record())
    nu = np.rint(10*features["nu"][test]).astype(int)
    output.update(fixed_window=np.isin(nu, [19, 20, 21, 28, 29]),
                  fixed_mass=features["bmass"][test] > .001, fixed_pairs=features["margin"][test] < -1.e-5)
    return output


def report(actions, y, sample, mask, name, t, which, event, energy):
    hits = mask & y
    n = mask.sum()
    m = hits.sum()
    flags = actions & mask
    tp = hits & flags
    failed_maps = np.unique(sample[hits])
    bad = np.unique(sample[hits & ~flags])
    return dict(t=t, scope=which, row=event, rule=name, n=int(n), large=int(m),
                flagged=int(flags.sum()), hits=int(tp.sum()), missed=int(m-tp.sum()),
                cost=float(flags.sum()/n) if n else None, recall=float(tp.sum()/m) if m else None,
                maps=len(np.unique(sample[mask])), involved=len(np.unique(sample[flags])),
                unsafe=len(failed_maps), missed_maps=len(bad),
                max_missed=float(energy[hits & ~flags].max(initial=0.)))


def run(rows):
    def values(k):
        return np.asarray([r[k] for r in rows], float)
    def truth(k):
        return np.asarray([r[k] == "True" for r in rows])
    features = {k: values(k) for k in FIELDS+["nu"]}
    model = np.asarray([r["model"] for r in rows])
    ok = truth("verified")
    t, angle, x = values("t"), values("theta"), values("nu")
    energy, resolution = values("w1"), values("fwhm")
    if not (np.isfinite(energy).all() and set(t) == {6., 11.6} and
            np.array_equal(ok, truth("ok") & truth("fine")) and len(rows) == 2*86*39
            and len(set(zip(model, t, x, strict=True))) == len(rows)):
        raise ValueError("Incomplete data, inconsistent joint mask or duplicates")
    y = energy > resolution
    models, actions = {}, {}
    visited = np.zeros(len(rows), int)
    for group in [*np.unique(angle), None]:
        key = f"hold_{group}" if group is not None else "transfer"
        test = (angle == group) & (t == 11.6) if group is not None else t == 6.
        mask = (t == 11.6) & ok & ~test
        if group is not None and np.any(angle[mask] == group):
            raise ValueError("Held-out angle in training")
        models[key] = {}
        decisions = fit(features, y, mask, test, models, key)
        for name, flags in decisions.items():
            actions.setdefault(name, np.zeros(len(rows), bool))[test] = flags
        visited[test] += 1
    if np.any(visited != 1):
        raise ValueError("Test split mismatch")
    actions["residual_only"] = ~truth("ok")
    results = []
    for temp in (11.6, 6.):
        on = t == temp
        for scope, use in [("verified", ok), ("coarse_pass", truth("ok")), ("saved", np.ones_like(ok))]:
            for name, flags in actions.items():
                for event, choose in [("all", on), ("second", on & (x == 2.)),
                                      ("outside_second", on & (x != 2.)), ("third", on & (x == 2.9))]:
                    results.append(report(flags, y, model, use & choose, name, temp, scope, event, energy))
                    if scope == "saved":
                        results.append(report(flags | ~truth("ok"), y, model, use & choose,
                                              name+"+fails", temp, scope, event, energy))
        for value in np.unique(angle):
            for name, flags in actions.items():
                results.append(report(flags, y, model, on & ok & (angle == value),
                                      name, temp, "theta", value, energy))
    detail = [dict(model=model[i], t=t[i], nu=x[i], verified=ok[i], large=y[i],
                   **{name: bool(flags[i]) for name, flags in actions.items()}) for i in range(len(rows))]
    return results, models, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("outputs/alarm_data"))
    args = parser.parse_args()
    prepare(args.out, input_files={str(f): digest(f) for f in
            [args.data/k for k in ("features.csv", "inputs.json", "run.json")]},
            budget=.2, seed=None, loss="W1 > FWHM", depth=3, leaf=30)
    with (args.data/"features.csv").open() as f:
        records, models, detail = run(list(csv.DictReader(f)))
    write_csv(args.out/"rates.csv", records)
    write_csv(args.out/"flags.csv", detail)
    json_dump(args.out/"models.json", models)
    for r in records:
        if r["scope"] == "verified" and r["row"] == "all":
            print(*(r[k] for k in "t rule n large flagged hits missed max_missed".split()))


if __name__ == "__main__":
    main()
