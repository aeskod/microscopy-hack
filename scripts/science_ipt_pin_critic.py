"""Stress tests of THF pinning duration and reset correspondence on a shared grid."""
import argparse
import csv
from pathlib import Path

import numpy as np

from cascade_science.landmarks import Landmarks
from science_ipt_impact import fetch
from science_ipt_observable_bank import ENERGY, NU
from science_ipt_qmc_data import checked, finish, record
from science_ipt_qmc_predict import crippa
from science_ipt_runs import CONTROL, digest, json_dump
from science_ipt_stm_predict import SETTINGS, sampling
from science_ipt_weights import write_csv

LEVELS = ("cpu", "eighth")
REGIONS = (1, 2, 3)
IDX = np.arange(2, 38)
X = NU[IDX]
TOL = 1e-8


def interpolate_attained(attained, y, known, target):
    """Use only ordered, consecutive source rows and never extrapolate."""
    known = known & np.isfinite(attained)
    ids = np.flatnonzero(known)
    x = attained[ids]
    z = np.full((len(target), y.shape[1]), np.nan)
    if np.any(np.diff(x) <= 0):
        return z
    for i, nu in enumerate(target):
        j = np.searchsorted(x, nu)
        if j < len(x) and abs(x[j]-nu) <= TOL:
            z[i] = y[ids[j]]
        elif j and abs(x[j-1]-nu) <= TOL:
            z[i] = y[ids[j-1]]
        elif 0 < j < len(x) and ids[j]-ids[j-1] == 1 and x[j]-x[j-1] <= .16:
            a = (nu-x[j-1])/(x[j]-x[j-1])
            z[i] = (1-a)*y[ids[j-1]]+a*y[ids[j]]
    return z


def fixed_region(land, use, k, shift, half, fwhm):
    x = land.x
    feat = land.features
    inside = abs(x-k-shift) <= half+TOL
    selected = inside & use
    pairs = selected[:-1] & selected[1:]
    jets = pairs & np.r_[False, use[:-2]] & np.r_[use[2:], False]
    p = land.pinned["main"].astype(float)
    if not jets.any():
        return dict(pin=None, j=None, resolved=False, at_edge=False, complete=False)
    i = np.argmax(np.where(jets, feat.excess, -np.inf))
    ix = np.flatnonzero(jets)
    return dict(pin=float(.05*np.sum((p[:-1]+p[1:])[pairs])),
                j=float((x[i]+x[i+1])/2), resolved=bool(feat.excess[i] > .5*fwhm),
                at_edge=bool(i == ix[0] or i == ix[-1]),
                complete=bool(jets.sum() == round(2*half/.1)))


def completed_regions(land, use, fwhm):
    x, p, j = land.x, land.pinned["main"] & use, land.features.excess
    edges = np.flatnonzero(np.diff(np.r_[False, p, False]))
    out = {k: dict(pin=None, j=None, resolved=False, at_edge=False, complete=False)
           for k in REGIONS}
    best = {}
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if a == 0 or b == len(x) or b-a < 3 or not (use[a-1] and use[b]):
            continue
        mid, end = (x[a]+x[b-1])/2, x[b-1]
        candidates = [k for k in REGIONS if k-.95-TOL <= mid < k+.05-TOL]
        if not candidates:
            continue
        k = candidates[0]
        priority = (b-a, -abs(end-k), -end)
        if k in best and priority <= best[k]:
            continue
        best[k] = priority
        reset = None
        # The two neighbors of J each use a four-row stencil. Refuse a gap.
        for i in range(b-1, min(b+2, len(j)-2)):
            if i >= 2 and use[i-2:i+4].all() and j[i] > max(.5*fwhm, j[i-1]) and j[i] >= j[i+1]:
                reset = float((x[i]+x[i+1])/2)
                break
        out[k] = dict(pin=float(end-x[a]), j=reset, resolved=reset is not None,
                      at_edge=False, complete=True)
    return out


def with_background(y):
    valid = np.isfinite(y).all(axis=1)
    out = y.copy()
    out[valid] += .20*y[valid].max(axis=1)[:, None]
    return out


def rows_for_pair(name, level, scenario, land, ref, use, fwhm, shift=0., half=.5, track=False):
    rows = []
    if track:
        a, b = completed_regions(land, use, fwhm), completed_regions(ref, use, fwhm)
    else:
        a = {k: fixed_region(land, use, k, shift, half, fwhm) for k in REGIONS}
        b = {k: fixed_region(ref, use, k, shift, half, fwhm) for k in REGIONS}
    for k in REGIONS:
        model, qmc = a[k], b[k]
        row = dict(name=name, level=level, scenario=scenario, k=k, support=int(use.sum()))
        row.update(model)
        row.update({"ref_"+key: value for key, value in qmc.items()})
        row["complete"] = model["complete"] and qmc["complete"]
        for key in ("pin", "j"):
            v, r = model[key], qmc[key]
            row["diff_"+key] = None if v is None or r is None else v-r
        rows.append(row)
    return rows


def compare_baseline(rows, source):
    with source.open(newline="") as stream:
        expected = {(r["name"], r["level"], int(r["k"])): r for r in csv.DictReader(stream)
                    if r["level"] in LEVELS and r["signal"] == "fc" and r["mask"] == "full"
                    and r["ref"] == "qmc2_nominal_e"}
    count = 0
    for r in rows:
        if r["scenario"] != "main":
            continue
        key = (r["name"], r["level"], r["k"])
        old = expected.pop(key)
        if str(r["complete"]) != old["complete"]:
            raise ValueError(f"Baseline completeness differs at {key}")
        for a, b in (("pin", "pin_main"), ("j", "j_position"), ("ref_pin", "ref_pin_main"),
                     ("ref_j", "ref_j_position")):
            if (r[a] is None) != (old[b] == "") or r[a] is not None and abs(r[a]-float(old[b])) > TOL:
                raise ValueError(f"Baseline feature {a} differs at {key}")
        count += 1
    if expected:
        raise ValueError("Uncompared baseline rows")
    return count


def summarize(maps, names):
    joint = {k: [] for k in REGIONS}
    for k in REGIONS:
        for name in names:
            a, b = (maps[level, name, k] for level in LEVELS)
            if a["complete"] and b["complete"]:
                joint[k].append((a, b))

    def count_pairs(pairs, key, direction, resolved=False):
        return sum(all(r[key] is not None and direction*r[key] >= .1-TOL
                       and (not resolved or r["resolved"] and r["ref_resolved"]) for r in pair)
                   for pair in pairs)

    out = dict(by_region={k: dict(
        complete=len(pairs),
        shorter=count_pairs(pairs, "diff_pin", -1),
        longer=count_pairs(pairs, "diff_pin", 1),
        j_early=count_pairs(pairs, "diff_j", -1),
        j_late=count_pairs(pairs, "diff_j", 1),
        j_early_resolved=count_pairs(pairs, "diff_j", -1, resolved=True),
        j_late_resolved=count_pairs(pairs, "diff_j", 1, resolved=True),
        j_both_resolved=sum(all(r["resolved"] and r["ref_resolved"] for r in p) for p in pairs),
        ref_at_edge=sum(any(r["ref_at_edge"] for r in pair) for pair in pairs),
        ipt_at_edge=sum(any(r["at_edge"] for r in pair) for pair in pairs))
        for k, pairs in joint.items()})
    for resolved in (False, True):
        tag = "_resolved" if resolved else ""
        for label, direction in (("early", -1), ("late", 1)):
            agreement = np.zeros((len(names), len(LEVELS), len(REGIONS)), bool)
            for i, name in enumerate(names):
                for j, level in enumerate(LEVELS):
                    for n, k in enumerate(REGIONS):
                        r = maps[level, name, k]
                        agreement[i, j, n] = r["complete"] and count_pairs(
                            [(r,)], "diff_j", direction, resolved) == 1
            out["same_two_"+label+tag] = int(np.sum(agreement.all(axis=1).sum(axis=1) >= 2))
            out["each_two_"+label+tag] = int(np.sum((agreement.sum(axis=2) >= 2).all(axis=1)))
            out["level_two_"+label+tag] = dict(zip(
                LEVELS, (agreement.sum(axis=2) >= 2).sum(axis=0).tolist(), strict=True))
    out["level"] = {}
    for level in LEVELS:
        regions = {}
        for k in REGIONS:
            full = [maps[level, name, k] for name in names if maps[level, name, k]["complete"]]
            regions[k] = dict(complete=len(full), shorter=count_pairs([(r,) for r in full], "diff_pin", -1),
                              longer=count_pairs([(r,) for r in full], "diff_pin", 1))
        scores = []
        for name in names:
            rs = [maps[level, name, k] for k in REGIONS]
            if all(r["complete"] for r in rs):
                scores.append((round(sum(abs(r["diff_pin"]) for r in rs)/len(rs), 10), name))
        scores.sort()
        out["level"][level] = dict(regions=regions, count_eligible=len(scores),
                                   top5=scores[:5], tied_best=[n for s, n in scores if s == scores[0][0]])
    out["control"] = {level: [maps[level, CONTROL, k] for k in REGIONS] for level in LEVELS}
    return out


def spectral_winners(path):
    """Context for the pin-only ranking, using the same complete model files."""
    with path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["ref"] == "qmc2_nominal_e" and r["level"] in LEVELS]
    out = {}
    for level in LEVELS:
        pool = [r for r in rows if r["level"] == level]
        out[level] = {metric: min(pool, key=lambda r: float(r[metric]))["name"]
                      for metric in ("w1", "width", "shape", "steps")}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bank", type=Path, default=Path("outputs/instruments"))
    parser.add_argument("--qmc", type=Path, default=Path("outputs/qmc_bank"))
    parser.add_argument("--baseline", type=Path, default=Path("outputs/pin_all/regions.csv"))
    args = parser.parse_args()
    names, _, paths, sources = fetch([args.bank])
    sources[str(args.baseline)] = digest(args.baseline)
    baseline_search = args.baseline.with_name("search.csv")
    sources[str(baseline_search)] = digest(baseline_search)
    cfg = checked(args.qmc, sources)
    opt, fwhm = SETTINGS["main"], cfg["fwhm"]
    op, _ = sampling(ENERGY, opt, oh=False)
    qmc = {}
    for axis in ("nominal", "integral"):
        q = crippa(args.qmc, opt, 2, axis)
        if q["reflected"]:
            raise ValueError("C2 requires two distinct sides")
        qmc[axis] = {s: Landmarks.measure(X, opt.energy, q[s][IDX]) for s in "eh"}
        qmc[axis]["common"] = ~q["ge"][IDX] & ~q["gh"][IDX]
        qmc[axis]["common"] &= qmc[axis]["e"].valid & qmc[axis]["h"].valid
        qmc[axis]["bg"] = Landmarks.measure(X, opt.energy, with_background(q["e"][IDX]))
        if axis == "nominal":
            extended = {s: Landmarks.measure(NU, opt.energy, q[s]) for s in "eh"}
            extended["common"] = ~q["ge"] & ~q["gh"] & extended["e"].valid & extended["h"].valid
            qmc["extended"] = extended
    scenarios = ("main", "toward", "outward", "core", "common_e", "common_h", "integral_e",
                 "integral_h", "background", "completed_e", "completed_h",
                 "extended_e", "extended_h")
    rows = []
    charge_deltas = []
    for level in LEVELS:
        for name, path in zip(names, paths[level], strict=True):
            with np.load(path, allow_pickle=False) as z:
                if not (np.array_equal(z["nu"], NU) and np.array_equal(z["w"], ENERGY)
                        and str(z["model"]) == name and str(z["level"]) == level
                        and float(z["T"]) == 11.6):
                    raise ValueError(f"Unexpected spectrum {path}")
                y = z["p6"].sum(axis=1)@op.T
                attained, present = z["attained"], z["present"]
            charge_deltas.extend(abs(attained[present]-NU[present]).tolist())
            nom = Landmarks.measure(X, opt.energy, y[IDX])
            integ = Landmarks.measure(X, opt.energy, interpolate_attained(attained, y, present, X))
            bg = Landmarks.measure(X, opt.energy, with_background(y[IDX]))
            ext = Landmarks.measure(NU, opt.energy, y)
            for scenario in scenarios:
                axis = "integral" if scenario.startswith("integral") else "nominal"
                land = integ if axis == "integral" else bg if scenario == "background" else nom
                if scenario.startswith("extended"):
                    axis, land = "extended", ext
                ref = qmc[axis]["bg" if scenario == "background" else "h" if scenario.endswith("_h") else "e"]
                use = land.valid & ref.valid
                if scenario.startswith(("common", "integral", "completed", "extended")):
                    use &= qmc[axis]["common"]
                rows.extend(rows_for_pair(name, level, scenario, land, ref, use, fwhm,
                                          shift={"toward": -.1, "outward": .1}.get(scenario, 0.),
                                          half=.4 if scenario == "core" else .5,
                                          track=scenario.startswith(("completed", "extended"))))
    baseline = compare_baseline(rows, args.baseline)
    tables = {s: {} for s in scenarios}
    for r in rows:
        tables[r["scenario"]][r["level"], r["name"], r["k"]] = r
    summary = {s: summarize(m, names) for s, m in tables.items()}
    summary["spectral_winners"] = spectral_winners(baseline_search)
    record(args.out, sources, control=CONTROL, fwhm=fwhm, scenarios=scenarios,
           levels=LEVELS, baseline_rows=baseline, max_ipt_charge_delta=max(charge_deltas))
    write_csv(args.out/"comparisons.csv", rows)
    json_dump(args.out/"summary.json", summary)
    finish(args.out)


if __name__ == "__main__":
    main()
