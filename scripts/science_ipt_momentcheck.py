"""Aggregate exact exclusions per state, per key and across discretizations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from science_ipt_ctcheck import read
from science_ipt_moments import RULES
from science_ipt_runs import CONTROL, digest, json_dump, prepare
from science_ipt_weights import write_csv


def identity(r):
    return r["model"], float(r["nu"]), int(r["start"]), int(r["trial"])


def within(r, rule):
    return all(0 <= float(r[k]) <= float(e) for k, e in zip(("dg", "ds", "dmf"), RULES[rule], strict=True))


def flag(r, key):
    if r[key] not in ("True", "False"):
        raise ValueError("Invalid flag")
    return r[key] == "True"


def checks(folder, name):
    rows = read(folder/"results.csv")
    drifts = read(folder/"checks.csv")
    indexed = {(identity(r), int(r["level"]), r["rule"]): r for r in rows}
    dz = {(identity(r), int(r["level"])): r for r in drifts}
    if len(indexed) != len(rows) or len(dz) != len(drifts):
        raise ValueError("Duplicate data")
    for (i, level, rule), r in indexed.items():
        if (i[0] != name or not 0 <= level < 6 or (i[-1] >= 0) != (r["source"] == "continuum_retry")
                or (r["source"] in ("nested", "bridge")) != (level < 4)):
            raise ValueError("Mislabeled source")
        if (rule == "wide" and int(r["size"]) != 256 or
                rule != "wide" and int(r["size"]) != (512 if level == 0 else 2048 if level == 5 else 1024)):
            raise ValueError("Mismatched prefix")
        if flag(r, "excluded") != bool(r["reason"] or flag(r, "facet_excluded") or flag(r, "band_excluded")):
            raise ValueError("Contradictory conclusion")
        if (level in (1, 5)) != ((i, level) in dz):
            raise ValueError("Incomplete precision check")
        if level in (1, 5) and (i, level-1, "sharp") not in indexed:
            raise ValueError("No smaller grid")
        if (level == 0 or level == 5) and rule == "tight":
            tags = ("coarser", "sharp", "tight")
            flags = [flag(indexed[i, level, k], "excluded") for k in tags]
            if flags != sorted(flags):
                raise ArithmeticError("Nonnested certificates on the same input")
    for i, level, _ in list(indexed):
        expected = RULES if level in (0, 5) else ("wide", "sharp")
        for rule in expected:
            if (i, level, rule) not in indexed:
                raise ValueError("Missing rule")
    if any((i, l, "sharp") not in indexed or int(d["count"]) != (512 if l == 1 else 1024)
           for (i, l), d in dz.items()):
        raise ValueError("Unmatched precision check")
    return rows, drifts


def groups(rows):
    out = defaultdict(list)
    for r in rows:
        out[identity(r)[:2]].append(r)
    return out


def aggregate(rows, level, rule, group):
    test = [r for r in rows if group == "all" or float(r["nu"]) != 0 and
            (group != "control" or r["model"] == CONTROL)]
    parts = groups(test)
    counts = dict(level=level, rule=rule, group=group, states=len(test), keys=len(parts),
                  extras=sum(int(r["trial"]) >= 0 for r in test))
    for label, field in (("pair", "original_pair"), ("facet", "facet_excluded"),
                         ("band", "band_excluded"), ("any", "excluded")):
        counts[label] = sum(flag(r, field) for r in test)
        counts[label+"_all"] = sum(all(flag(r, field) for r in g) for g in parts.values())
    counts.update(earlier_failure=sum(bool(r["reason"]) for r in test),
                  pair_survived=sum(not flag(r, "original_pair") and flag(r, "excluded") for r in test),
                  facet_only=sum(flag(r, "facet_excluded") and not flag(r, "original_pair") for r in test),
                  band_only=sum(flag(r, "band_excluded") and not flag(r, "facet_excluded") and
                                not flag(r, "original_pair") for r in test),
                  some=sum(any(flag(r, "excluded") for r in v) for v in parts.values()),
                  affected_models=len({k[0] for k, v in parts.items() if all(flag(r, "excluded") for r in v)}))
    return counts


def common(rows, drifts, ref, rule):
    subset = groups([r for r in rows if r["rule"] == rule])
    samples = groups(drifts)
    levels = (0, 5) if rule in ("coarser", "tight") else tuple(range(6))
    result = []
    for key, count in sorted(ref.items()):
        entries = subset[key]
        tests = samples[key]
        if len([r for r in entries if r["level"] == "0"]) != count:
            raise ValueError("Different number of initial trajectories")
        expected = {identity(r)[:3] for r in entries if r["level"] == "0"}
        complete = all({identity(r)[:3] for r in entries if int(r["level"]) == l and int(r["trial"]) < 0}
                       == expected for l in levels)
        at_least_one = all(any(int(r["level"]) == l for r in entries) for l in levels)
        stable = bool(tests) and all(within(r, rule) for r in tests)
        anybad, allbad = any(flag(r, "excluded") for r in entries), all(flag(r, "excluded") for r in entries)
        result.append(dict(model=key[0], nu=key[1], rule=rule, starts=count,
                           complete=complete, covered=at_least_one, precision=stable,
                           at_least_one=anybad, all_observed=allbad, all_grids=complete and allbad,
                           same_sign=allbad and all(flag(r, "band_excluded") for r in entries)
                           and (all(int(r["difference_lo"]) > 0 for r in entries) or
                                all(int(r["difference_hi"]) < 0 for r in entries)),
                           combined=complete and allbad and stable,
                           **{f: max(float(r[f]) for r in tests) for f in ("dg", "ds", "dmf")}))
    return result


def precision(rows):
    out = []
    for level in (1, 5):
        for group in ("all", "control"):
            test = [r for r in rows if int(r["level"]) == level and (group == "all" or r["model"] == CONTROL)]
            result = dict(level=level, group=group, count=len(test))
            for key in ("dg", "ds", "dmf"):
                values = np.array([float(r[key]) for r in test])
                if not np.isfinite(values).all() or np.min(values) < 0:
                    raise ValueError("Bad drift")
                for p in (50, 95, 99, 100):
                    result[f"{key}_p{p}"] = float(np.percentile(values, p))
            result.update({k: sum(within(r, k) for r in test) for k in RULES})
            out.append(result)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--source", default="moments")
    a = ap.parse_args()
    src = a.root/a.source
    index = a.root/"nested_with_bridge/catalog.csv"
    inputs = [src/"run.json", index]
    config = json.loads(inputs[0].read_text())["settings"]
    if config["rules"] != {k: list(v) for k, v in RULES.items()} or CONTROL not in config["models"]:
        raise ValueError("Wrong protocol")
    records, tests = [], []
    for name in config["models"]:
        inputs.extend(src/name/k for k in ("results.csv", "statistics.jsonl", "checks.csv"))
        r, d = checks(src/name, name)
        records.extend(r)
        tests.extend(d)
    ref = {(r["model"], float(r["nu"])): int(r["starts"]) for r in read(index) if r["model"] in config["models"]}
    if set(ref) != set(groups(records)):
        raise ValueError("Keys do not match the starting population")
    prepare(a.out, inputs={str(f): digest(f) for f in inputs}, rules=RULES, seed=None)
    counts, full, summary = [], [], dict(reasons=dict(Counter(r["reason"] for r in records if r["reason"])))
    for level, rule in sorted({(int(r["level"]), r["rule"]) for r in records}):
        sample = [r for r in records if int(r["level"]) == level and r["rule"] == rule]
        counts.extend(aggregate(sample, level, rule, tag) for tag in ("all", "nonzero", "control"))
    for rule in RULES:
        grid = common(records, tests, ref, rule)
        full.extend(grid)
        summary[rule] = []
        for group in ("all", "nonzero", "control"):
            sub = [r for r in grid if group == "all" or r["nu"] != 0 and
                   (group != "control" or r["model"] == CONTROL)]
            row = dict(group=group, keys=len(sub), models=len({r["model"] for r in sub if r["combined"]}))
            row.update({k: sum(r[k] for r in sub) for k in ("complete", "covered", "precision", "at_least_one",
                       "all_observed", "all_grids", "same_sign", "combined")})
            summary[rule].append(row)
    write_csv(a.out/"counts.csv", counts)
    write_csv(a.out/"precision.csv", precision(tests))
    write_csv(a.out/"catalog.csv", full)
    write_csv(a.out/"survivors.csv", [r for r in records if r["rule"] == "sharp" and not flag(r, "excluded")])
    json_dump(a.out/"summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
