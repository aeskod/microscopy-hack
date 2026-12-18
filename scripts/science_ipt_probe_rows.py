"""Profile all gate and bias hypotheses after replacing selected theoretical rows."""
import argparse
from collections import Counter
from dataclasses import replace
from itertools import product, combinations
from pathlib import Path

from cascade_hunters.baseline import Baseline
from cascade_hunters.io import data_dir, mirrored
import numpy as np

from cascade_matcher import physical as ph
from cascade_matcher.benchmark import dev_cases
from science_ipt_probe_impact import (
    STEPS, read_archive, read_atlas, spectra, match_resolution, read_json,
)
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv

CASES = ["pe_3317", "pe_7450"]
NAMES = ["th1.02_xi10_eps6", "th1.08_w0.9_xi10_eps6"]
BINS = np.arange(41)


def make_pair(name, atlas, hashes, level, status):
    release, _, pars = read_archive(name)
    f, data, manifest = atlas
    archived = match_resolution(release.w, np.stack([release.Af, release.Ac]), .25)
    w, v, i, _ = spectra(f[name][level], level, release, pars, hashes[name], data[name, level],
                         manifest, Counter(), verified=False)
    if list(i) != list(range(len(release.nu))):
        raise ValueError("Missing replacements")
    fresh = match_resolution(w, v, STEPS[level][0])
    for j, nu in enumerate(release.nu):
        before, after = archived[:, j], fresh[:, j]
        r = data[name, level][nu]
        status.append(dict(name=name, nu=nu, status=r["status"], verified=r["verified"],
                           relative_f=np.linalg.norm(after[0]-before[0])/np.linalg.norm(before[0]),
                           relative_c=np.linalg.norm(after[1]-before[1])/np.linalg.norm(before[1])))
    return [mirrored(replace(release, Af=a, Ac=c)) for a, c in [archived, fresh]]


def paths(search, sample):
    """Factor the per-path dot product and squared norm into one term per |nu|.

    All operations before the final normalization act on each gate separately.
    An intervention replaces both signs and both channels of a given row.
    """
    observed = search.observation(sample, False)
    c = search.cascades[0]
    params, nf = ph._gate_hypotheses(sample["gate"], c.nu[-1], True)
    index = ph._nearest(c.nu, nf)
    ep = np.array(list(product(ph.ENERGY_OFFSETS, ph.TIP_SLOPES)))
    shift = np.rint((ep[:, 0, None, None]+ep[:, 1, None, None]*nf)/ph.SHIFT_STEP).astype(int)
    shift = np.clip(shift+ph.SHIFT_MAX, 0, 2*ph.SHIFT_MAX)
    cols = np.rint(abs(c.nu[index])*10).astype(int)
    matrix = np.zeros((3, 2, 2, len(ep)*len(params), len(BINS)))
    for a, warm in enumerate((0., 1., 2.)):
        flat, power = search._bank(warm, False, ph.SHIFT_MAX)
        corr = (observed.astype(np.float32)@flat).reshape(len(observed), *power.shape)
        for z in range(2):
            dot = corr[np.arange(len(observed)), z, index, shift]
            length = power[z, index, shift]
            for j, data in enumerate((dot, length)):
                m = matrix[a, z, j].reshape(*shift.shape[:2], len(BINS))
                np.add.at(m, (np.arange(len(ep))[:, None, None],
                              np.arange(len(params))[None, :, None], cols), data)
    # Flatten order = temperature proxy, energy calibration, gate calibration.
    m = matrix.transpose(1, 2, 0, 3, 4).reshape(2, 2, -1, len(BINS))
    return m, np.linalg.norm(observed), params, ep


def profile(metrics, subsets):
    m, norm, params, ep = metrics
    a, b = m
    winners, scores = [], []
    base = a.sum(axis=-1)
    change = (b-a).transpose(0, 2, 1)
    for group in np.array_split(subsets, (len(subsets)+63)//64):
        v, w = base[:, None, :]+group@change
        table = v/(norm*np.sqrt(w)+1.e-12)
        path = table.argmax(axis=1)
        scores.extend(table[np.arange(len(path)), path])
        for p in path:
            q, g = divmod(p, len(params))
            warmth, e = divmod(q, len(ep))
            winners.append([warmth, *params[g], *ep[e]])
    return np.array(scores), np.array(winners)


def design(status):
    legs = [("archive", ()), ("new", tuple(BINS))]
    for a, b in combinations(range(42), 2):
        if a == 0 and b == 41:
            continue
        legs.extend([(f"put_{a}_{b-1}", range(a, b)), (f"drop_{a}_{b-1}",
                     [j for j in BINS if j < a or j >= b])])
    for kind in ("verified", "unverified"):
        legs.append((kind, [int(round(10*x["nu"])) for x in status
                             if (x["verified"] == "True") == (kind == "verified")]))
    return [k for k, _ in legs], np.array([np.isin(BINS, list(v)) for _, v in legs], dtype=float)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--atlas", type=Path, default=Path("outputs/resolution_full02"))
    p.add_argument("--old", type=Path, required=True, help="archive_matched.json of unchanged probe")
    p.add_argument("--new", type=Path, required=True, help="Level's complete 86-candidate scores")
    p.add_argument("--level", choices=STEPS, default="eighth")
    a = p.parse_args()
    target = [read_json(f)["probe_scores"] for f in (a.old, a.new)]
    base = Baseline()
    hashes = {name: digest(data_dir()/"theory/ipt"/(name+".npz")) for name in base.cand}
    atlas = read_atlas(a.atlas, hashes)
    dev = {c.id: c for c in dev_cases() if c.id in CASES}
    extra = {str(p): digest(p) for p in (a.old, a.new, a.atlas/"results.json")}
    for i, case in dev.items():
        for k in case.sample:
            extra[i+"/"+k] = digest(data_dir()/"pseudo/dev"/i/(k+".npy"))
    prepare(a.out, seed=None, cases=CASES, names=NAMES, hashes=hashes, reference=extra)
    rows, changes, stat = [], [], []
    values = {}
    for name in NAMES:
        cascades = make_pair(name, atlas, hashes, a.level, stat)
        labels, subsets = design([x for x in stat if x["name"] == name])
        search = ph.PhysicalSearch.__new__(ph.PhysicalSearch)
        search.cascades = cascades
        search.bias = base.bias
        search.template_sets = {}
        search.supports = np.array([c.nu[-1] for c in cascades])
        for key, case in dev.items():
            score, winner = profile(paths(search, case.sample), subsets)
            err = max(abs(score[j]-dict(t[key])[name]) for j, t in enumerate(target))
            if err > 5.e-7 or case.answer["cascade"] != NAMES[0]:
                raise ArithmeticError(f"Changed reference or labels: {key} {name} {err}")
            values[key, name] = score
            for s, v, best in zip(labels, score, winner, strict=True):
                rows.append(dict(id=key, name=name, intervention=s, score=v,
                                 **dict(zip(("warmth", "gate_offset", "gate_scale", "quadratic",
                                             "offset", "slope"), best, strict=True))))
            print(key, name, "endpoint error", err, flush=True)
    for key in CASES:
        for j, group in enumerate(labels):
            for mode in ("both", "truth_only", "rival_only"):
                base_ix = int(group.startswith("drop_") or group == "new")
                left = values[key, NAMES[0]][base_ix if mode == "rival_only" else j]
                right = values[key, NAMES[1]][base_ix if mode == "truth_only" else j]
                others = [(w, v) for w, v in target[base_ix][key] if w not in NAMES]
                third, alt = max(others, key=lambda q: q[1])
                win = (NAMES[0] if left >= right else NAMES[1]) if max(left, right) > alt else third
                changes.append(dict(id=key, intervention=group, mode=mode, left=left, right=right,
                                    gap=left-right, background=base_ix, alt=alt, third=third, win=win))
    for name, table in (("fits", rows), ("swaps", changes), ("rows", stat)):
        write_csv(a.out/(name+".csv"), table)
    json_dump(a.out/"digest.json", {p.name: digest(p) for p in sorted(a.out.glob("*.csv"))})


if __name__ == "__main__":
    main()
