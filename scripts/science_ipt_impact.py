"""Compare observable consequences of numerical changes and parameter steps."""
import argparse
from dataclasses import dataclass, fields
from pathlib import Path
import json

import numpy as np
from scipy.spatial.distance import cdist

from cascade_science.cascade_signal import Features, compare, describe, edges, events, match
from science_ipt_observable_bank import ENERGY, NU, INSTRUMENTS, fwhm
from science_ipt_resolution_atlas import PAIRS, require, rows
from science_ipt_runs import CONTROL, CANDIDATE, SCREEN, digest, prepare
from science_ipt_weights import write_csv

LEVEL_PAIRS = (("archive", "cpu"), ("archive", "fp64"), ("archive", "eighth"),
               ("archive", "narrow"), *PAIRS, ("quarter", "reduced"), ("eighth", "narrow"))
SETTINGS = {
    "primary": ("p116", 36., 0.), "inner": ("p116", 28., 0.),
    "outer": ("p116", 48., 0.), "mix": ("p116", 36., .1),
    "cold": ("p6", 36., 0.), "cold_mix": ("p6", 36., .1),
}


@dataclass
class RowBank:
    observed: Features
    present: np.ndarray
    ok: np.ndarray
    margin: np.ndarray


def fetch(folders):
    """Verify all processed files and the order of indexed model parameters."""
    names, params, banks, sources = [], [], {}, {}
    for root in folders:
        for f in ("models.csv", "records.csv", "run.json"):
            sources[str(root/f)] = digest(root/f)
        index = rows(root/"models.csv")
        models = [r["name"] for r in index]
        points = [[float(r[k]) for k in ("theta", "eps", "w0w1")] for r in index]
        if names and (names != models or params != points):
            raise ValueError("Different parameter atlas")
        names, params = models, points
        config = json.loads((root/"run.json").read_text())["settings"]
        for level in config["levels"]:
            if level in banks:
                raise ValueError("Duplicate level")
            banks[level] = []
        for row in rows(root/"records.csv"):
            p = root/row["level"]/(row["model"]+".npz")
            if digest(p) != row["sha"] or not row["model"] == names[len(banks[row["level"]])]:
                raise ValueError(f"Mismatched observable {p}")
            banks[row["level"]].append(p)
    if len(names) != 86 or any(len(b) != len(names) for b in banks.values()):
        raise ValueError("Incomplete model grid")
    return names, np.array(params), banks, sources


def read_bank(files, key, width, mix):
    maps, present, valid, margins = [], [], [], []
    use = abs(ENERGY) <= width
    for file in files:
        with np.load(file, allow_pickle=False) as f:
            require(str(f["model"]) == file.stem and str(f["level"]) == file.parent.name
                    and np.array_equal(f["nu"], NU) and np.array_equal(f["w"], ENERGY), file)
            s = f[key]
            maps.append(s[:, 0, use]+mix*s[:, 1, use])
            present.append(f["present"])
            valid.append(f["verified"] if file.parent.name != "archive" else f["present"])
            margins.append(f["margin"])
    feat = describe(ENERGY[use], np.stack(maps), width=width)
    require(np.array_equal(np.isfinite(feat.area), present), "Incorrect absent states")
    return RowBank(feat, np.stack(present), np.stack(valid), np.stack(margins))


def select(bank, index):
    f = bank.observed
    data = {fld.name: getattr(f, fld.name)[index] for fld in fields(f) if fld.name != "dw"}
    return RowBank(Features(dw=f.dw, **data), bank.present[index], bank.ok[index], bank.margin[index])


def summarize(pair, values, mask, fwhm, label):
    n = int(mask.sum())
    vals = dict(pair, mask=label, n=n)
    for key, v in values.items():
        q = np.quantile(v[mask], [.5, .95, .99, 1]) if n else [None]*4
        vals.update({key+"_"+k: x for k, x in zip(("median", "p95", "p99", "max"), q, strict=True)})
        if key in ("transport", "width", "centroid"):
            vals[key+"_half"] = int((mask & (v > fwhm/2)).sum())
            vals[key+"_full"] = int((mask & (v > fwhm)).sum())
    return vals


def event_detail(common, a, b, kind, cutoff, tol, tag, labels, details):
    u, ok = events(a.observed, common, kind, cutoff)
    v, ok2 = events(b.observed, common, kind, cutoff)
    require(np.array_equal(ok, ok2), "Inconsistent event support")
    count = dict(eligible=0, full=0, same_number=0, same_full=0, exact=0, stable=0,
                 affected=0, union=0, before=0, after=0, matches=0, moved=0, missed=0, new=0)
    full_size = len(NU)-5 if kind == "edge" else len(NU)-4
    for i, (x, y) in enumerate(zip(u, v, strict=True)):
        valid = int(ok[i].sum())
        if not valid:
            continue
        left, right = np.flatnonzero(x), np.flatnonzero(y)
        paired = match(left, right, tolerance=tol)
        count["eligible"] += 1
        count["full"] += int(valid == full_size)
        count["same_number"] += int(len(left) == len(right))
        count["same_full"] += int(valid == full_size and len(left) == len(right))
        count["exact"] += int(np.array_equal(x, y))
        count["stable"] += int(len(paired) == len(left) == len(right))
        count["affected"] += int(len(paired) != len(left) or len(paired) != len(right))
        count["union"] += int(bool(len(left)+len(right)))
        count["before"] += len(left)
        count["after"] += len(right)
        count["matches"] += len(paired)
        count["moved"] += sum(p != q for p, q in paired)
        count["missed"] += len(left)-len(paired)
        count["new"] += len(right)-len(paired)
        if details is not None and tol == 1:
            def positions(ind):
                return " ".join(f"{(j+(.5 if kind == 'edge' else 0))/10:.2f}" for j in ind)
            details.append(dict(**tag, model=labels[i], kind=kind, cut=cutoff, windows=valid,
                                before=positions(left), after=positions(right), matches=len(paired)))
    return dict(**tag, kind=kind, cutoff=cutoff, tolerance=tol/10., windows=int(ok.sum()), **count)


def analyze_pair(tags, a, b, resolution, tables, names=None, extra=False):
    stats, event_counts, details, observations = tables
    values = compare(a.observed, b.observed)
    valid = a.ok & b.ok
    for label, good in (("saved", a.present & b.present), ("joint", valid)):
        stats.append(summarize(tags, values, good, resolution, label))
        setup = dict(tags, mask=label)
        criteria = [("edge", .5*resolution), ("center", .025)]
        if extra:
            criteria.extend([("edge", .25*resolution), ("edge", resolution)])
        for kind, cutoff in criteria:
            for tol in (1, 2):
                event_counts.append(event_detail(good, a, b, kind, cutoff, tol, setup, names,
                                                  details if extra else None))
    if not extra:
        return
    for i, name in enumerate(names):
        for j, x in enumerate(NU):
            observations.append(dict(**tags, model=name, nu=x, verified=bool(valid[i, j]),
                                before_ok=bool(a.ok[i, j]), after_ok=bool(b.ok[i, j]),
                                margin_a=a.margin[i, j], margin_b=b.margin[i, j],
                                **{k: r[i, j] for k, r in values.items()}))


def rank(data, other, names, params, tag, delta):
    """Fixed axes and support. The second bank acts as the library.

    Additionally test robustness using a truth-dependent mask for diagnostics
    only. For each competitor omit unsupported distances from its lower bound.
    """
    x, y = data.observed.cdf, other.observed.cdf
    vx, vy = data.ok.copy(), other.ok.copy()
    available = (data.present & other.present).all(axis=0)
    if delta:
        x, y = np.diff(x, axis=1), np.diff(y, axis=1)
        vx, vy = vx[:, 1:] & vx[:, :-1], vy[:, 1:] & vy[:, :-1]
        available = available[1:] & available[:-1]
    if not available.any():
        return []
    dw = data.observed.dw
    distances = np.stack([cdist(a, b, "cityblock") for a, b in
                          zip(x.transpose(1, 0, 2), y.transpose(1, 0, 2), strict=True)])*dw
    fixed = distances[available].mean(axis=0)
    if not np.isfinite(fixed).all():
        raise ValueError("Nonfinite cost")
    rows = []
    for i, name in enumerate(names):
        order = np.argsort(fixed[i], kind="stable")
        win = int(order[0])
        error = abs(params[i]-params[win])
        use = (vx[i] & vy[i] & available)
        observed = distances[use, i, :]
        known = vy[:, use].T
        # For the true candidate every included entry is known.
        low = np.where(known, observed, 0.).sum(axis=0)
        if not np.isfinite(low).all():
            raise ArithmeticError("Invalid masked distance")
        strict = bool(use.any() and low[i] < min(np.delete(low, i)))
        above = int(((low < low[i]) & known.all(axis=0)).sum())
        rows.append(dict(**tag, delta=delta, model=name, winner=names[win],
                         truth_rank=int(np.flatnonzero(order == i)[0]+1), best=fixed[i, win],
                         true=fixed[i, i], runner=fixed[i, order[1]], observed=int(available.sum()),
                         exact=i == win, near=bool((error <= [.021, 1.0001, 1.e-7]).all()),
                         theta=error[0], eps=error[1], w0w1=error[2], verified=int(use.sum()),
                         guaranteed=strict, disproved=bool(above), alternatives=int((low <= low[i]).sum())-1))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--banks", type=Path, nargs="+", default=[Path("outputs/instruments")])
    ap.add_argument("--settings", nargs="+", choices=SETTINGS, default=tuple(SETTINGS))
    ap.add_argument("--levels", nargs="+")
    ap.add_argument("--pairs", nargs="+", help="level1,level2")
    ap.add_argument("--neighbors", nargs="+", default=["eighth"])
    a = ap.parse_args()
    names, params, files, sources = fetch(a.banks)
    levels = a.levels or list(files)
    pairs = [(p, q) for p, q in LEVEL_PAIRS if p in levels and q in levels]
    if a.pairs:
        pairs = [tuple(x.split(",")) for x in a.pairs]
    require(all(l in files for l in levels) and len(pairs) > 0 and
            all(p in levels and q in levels for p, q in pairs), "Incompatible grid or comparisons")
    prepare(a.out, inputs=sources, seed=None, settings={k: SETTINGS[k] for k in a.settings},
            levels=levels, pairs=pairs, neighbors=a.neighbors, filling=list(NU))
    tables = ([], [], [], [])
    ranking, profiles = [], []
    for setting in a.settings:
        key, width, mix = SETTINGS[setting]
        resolution = fwhm(*INSTRUMENTS[key])
        levels_data = {k: read_bank(files[k], key, width, mix) for k in levels}
        for level, bank in levels_data.items():
            f = bank.observed
            for i, model in enumerate(names):
                if model not in (CONTROL, SCREEN, CANDIDATE) and setting not in ("primary", "cold"):
                    continue
                for j, nu in enumerate(NU):
                    profiles.append(dict(level=level, setting=setting, model=model, nu=nu,
                                         verified=bank.ok[i, j], area=f.area[i, j],
                                         width=f.width[i, j], centroid=f.centroid[i, j],
                                         central=f.central[i, j], imbalance=f.imbalance[i, j],
                                         dip=f.dip[i, j], edge=f.excess[i, j] if j < len(NU)-1 else None))
        for p, q in pairs:
            tag = dict(setting=setting, left=p, right=q, resolution=resolution)
            full = setting in ("primary", "cold")
            analyze_pair(tag, levels_data[p], levels_data[q], resolution, tables, names, full)
            if full:
                for l, r in ((p, q), (q, p)):
                    for delta in (False, True):
                        ranking.extend(rank(levels_data[l], levels_data[r], names, params,
                                            dict(setting=setting, left=l, right=r), delta))
        for k in a.neighbors:
            for (d, step), ix in edges(params).items():
                u, v = np.array(ix).T
                tag = dict(setting=setting, left=k, right=f"{d}+{step}", resolution=resolution)
                analyze_pair(tag, select(levels_data[k], u), select(levels_data[k], v), resolution, tables)
        print(setting, len(tables[0]), len(tables[1]), len(ranking), flush=True)
        del levels_data
    for name, records in zip(("distances", "events", "locations", "states", "recovery", "lines"),
                             (*tables, ranking, profiles), strict=True):
        if records:
            write_csv(a.out/(name+".csv"), records)


if __name__ == "__main__":
    main()
