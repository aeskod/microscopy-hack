"""Causal replacements of separate filling rows in the two top hypotheses."""
import argparse
from collections import Counter
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path

from cascade_hunters.baseline import Baseline
from cascade_hunters.io import data_dir
import numpy as np

from cascade_matcher.benchmark import dev_cases
from cascade_matcher.physical import PhysicalSearch, _gate_hypotheses, ENERGY_OFFSETS, TIP_SLOPES, SHIFT_MAX
from science_ipt_probe_rows import (BINS, CASES, NAMES, make_pair, paths, profile, read_atlas,
                                     read_json)
from science_ipt_qmc_data import record, finish
from science_ipt_runs import DATA_ID, digest, prepare
from science_ipt_weights import write_csv


TARGET = ((0, 20), (0, 29), (1, 19))
NEW_CASES = ["pe_9846", "pe_3207", "pe_9812"]


def engine(cascades, base):
    s = PhysicalSearch.__new__(PhysicalSearch)
    s.cascades, s.template_sets = cascades, {}
    s.supports = np.array([m.nu[-1] for m in cascades])
    s.bias = base.bias
    return s


def swap(pair, use):
    a, b = pair
    if not np.array_equal(a.nu, b.nu) or not np.array_equal(a.w, b.w):
        raise ValueError("Altering a grid is not a row replacement")
    mask = use[np.rint(10*abs(a.nu)).astype(int), None].astype(bool)
    return replace(a, Af=np.where(mask, b.Af, a.Af), Ac=np.where(mask, b.Ac, a.Ac))


def original(s, sample):
    """Run the original search in all three temperature alternatives."""
    observed = s.observation(sample, False)
    gates = [(np.flatnonzero(s.supports == u), *_gate_hypotheses(sample["gate"], u, True))
             for u in np.unique(s.supports)]
    pairs = list(product(ENERGY_OFFSETS, TIP_SLOPES))
    a = [s._search_bank(observed, gates, t, pairs, False, SHIFT_MAX) for t in (0., 1., 2.)]
    return [max(m[i][0] for m in a) for i in range(len(s.cascades))]


def subsets(available, same):
    groups = [()]+[(i,) for i in available]+list(combinations(available, 2))
    if same:
        if not set(TARGET) <= set(available):
            raise ValueError("Unrecognized target support")
        groups.append(TARGET)
    lookup, parts, masks = [], [], []
    for side in (0, 1):
        pieces = [tuple(j for key, j in g if key == side) for g in groups]
        index = {u: i for i, u in enumerate(dict.fromkeys(pieces))}
        lookup.append(np.asarray([index[v] for v in pieces]))
        parts.append(list(index))
        masks.append(np.array([np.isin(BINS, t) for t in index], float))
    return groups, lookup, parts, masks


def work(base, case, level, atlas, hashes, scores, table, controls, stats):
    obs = case.sample
    ranked = [dict(v[case.id]) for v in scores]
    names = [case.answer["cascade"], max(ranked[1], key=ranked[1].get)]
    if names[0] == names[1] or max(ranked[0], key=ranked[0].get) != names[0]:
        raise ValueError("Not a flip")
    if len(set(ranked[0]) & set(ranked[1])) != 86:
        raise ValueError("Incomplete set of contestants")
    logs = []
    pairs = [make_pair(k, atlas, hashes, level, logs) for k in names]
    entries = [(i, int(b)) for i, pair in enumerate(pairs)
               for b in np.unique(np.rint(abs(pair[0].nu)*10))]
    groups, indices, parts, choices = subsets(entries, names == NAMES)
    profiled = []
    for j in range(2):
        mask = np.vstack((choices[j], 1.-choices[j]))
        val, _ = profile(paths(engine(pairs[j], base), obs), mask)
        profiled.append(val.reshape(2, -1))
    header = dict(case=case.id, level=level, truth=names[0], rival=names[1])
    for bg in (0, 1):
        ref = ranked[bg]
        other = max((k for k in ref if k not in names), key=ref.get)
        values = np.array([profiled[j][bg, indices[j]] for j in (0, 1)])
        left, right = values
        err = max(abs(values[j, 0]-ref[names[j]]) for j in (0, 1))
        if err > 5.e-7:
            raise ArithmeticError(f"Endpoint mismatch {err}")
        gap = left-np.maximum(right, ref[other])
        pairs_gap = left-right
        flip = gap*gap[0] < 0
        total = Counter(len(g) for g in groups)
        flipped = Counter(len(g) for v, g in zip(flip, groups, strict=True) if v)
        selected = {0, len(groups)-1}
        selected.update(i for i, g in enumerate(groups) if set(g) <= set(TARGET))
        for size in sorted(total):
            eligible = np.flatnonzero([len(g) == size for g in groups])
            if not len(eligible):
                continue
            best = int(eligible[np.argmax(gap[eligible]*(2*bg-1))])
            selected.add(best)
            stats.append(dict(**header, background=bg, size=size, count=total[size],
                              flipped=flipped[size], before=gap[0], extreme=gap[best],
                              changes=str(groups[best]), closest=float(np.min(abs(gap[eligible])))))
        for i, g in enumerate(groups):
            winner = names[0] if gap[i] > 0 else names[1] if right[i] > ref[other] else other
            row = dict(**header, background=bg, size=len(g), changes=str(g), left=left[i],
                       right=right[i], gap=gap[i], pair_gap=pairs_gap[i], flips=flip[i],
                       third=other, alt=ref[other], winner=winner)
            table.append(row)
        # Restore or perturb actual arrays, not precomputed dot products.
        active = sorted(selected)
        for chunk in np.array_split(active, (len(active)+5)//6):
            batch = [swap(pairs[j], np.abs(bg-choices[j][indices[j][i]]))
                     for i in chunk for j in range(2)]
            actual = np.array(original(engine(batch, base), obs)).reshape(-1, 2)
            for i, val in zip(chunk, actual, strict=True):
                diff = float(max(abs(val-values[:, i])))
                if diff >= 5.e-7 or (val[0] > max(val[1], ref[other])) != (gap[i] > 0):
                    raise ArithmeticError(f"Original search disagrees on {i}, error={diff}")
                controls.append(dict(**header, background=bg, changes=str(groups[i]),
                                     difference=diff, left=val[0], right=val[1], gap=gap[i]))
    return [dict(**header, **r) for r in logs]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--atlas", type=Path, default=Path("outputs/resolution_full02"))
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--fresh", type=Path, required=True)
    p.add_argument("--level", choices=["eighth", "narrow"], default="eighth")
    p.add_argument("--new-release", action="store_true")
    args = p.parse_args()
    ids = (NEW_CASES if args.level == "eighth" else ["pe_2601"]) if args.new_release else CASES
    cases = {c.id: c for c in dev_cases() if c.id in ids}
    if set(cases) != set(ids):
        raise ValueError("Unexpected dev release")
    scores = [read_json(f)["probe_scores"] for f in (args.archive, args.fresh)]
    base = Baseline()
    hashes = {n: digest(data_dir()/"theory/ipt"/(n+".npz")) for n in base.cand}
    atlas = read_atlas(args.atlas, hashes)
    inputs = {str(f): digest(f) for f in [args.archive, args.fresh, args.atlas/"results.json",
              args.atlas/"run.json", data_dir()/"pseudo/dev/answers.csv"]}
    inputs.update({str(f): digest(f) for i in ids for f in (data_dir()/"pseudo/dev"/i).glob("*.npy")})
    info = dict(cases=ids, targets=TARGET, level=args.level, archive_hashes=hashes)
    if args.new_release:
        record(args.out, inputs, **info)
    else:
        prepare(args.out, reference=inputs, seed=None, original=DATA_ID, **info)
    table, log, controls, stats = [], [], [], []
    for i in ids:
        log.extend(work(base, cases[i], args.level, atlas, hashes, scores, table, controls, stats))
        print(i, len(table), len(controls), flush=True)
    for k, v in [("swaps", table), ("numerics", log), ("original", controls), ("summary", stats)]:
        write_csv(args.out/(k+".csv"), v)
    finish(args.out)


if __name__ == "__main__":
    main()
