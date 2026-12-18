"""Track resolved local peaks on the saved 11.6 K IPT maps."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve, find_peaks, peak_widths

if __package__:
    from . import science_ipt_resolution_atlas as atlas
    from .science_ipt_runs import DATA_ID, KB, data_path, digest, json_dump
else:
    import science_ipt_resolution_atlas as atlas
    from science_ipt_runs import DATA_ID, KB, data_path, digest, json_dump


CONTROL = "th1.06_xi10_eps6"
MODELS = (
    CONTROL, "th1.04_xi10_eps6", "th1.08_xi10_eps6", "th1.06_xi10_eps5",
    "th1.06_xi10_eps7", "th1.06_w0.7_xi10_eps6", "th1.06_w0.9_xi10_eps6",
    "th1.08_w0.7_xi10_eps10",
)
LEVELS = ("cpu", "fp64", "hybrid", "quarter", "eighth", "reduced", "sixteenth", "narrow")
GRID = atlas.GRID[:39]
DW = 1/16
ENERGY = np.arange(-68., 68.+DW, DW)
TEMPERATURE = 11.6
MODULATION = 1.
PROMINENCE = .05
BALANCE_STEP = .20
MASKS = ("verified", "saved")
PROBES = {"f36": (36., 0.), "f28": (28., 0.), "f44": (44., 0.), "fc36": (36., .25)}
KINDS = ("birth", "death", "rapid", "exchange")


def stm_kernel():
    kt = KB*TEMPERATURE
    amplitude = np.sqrt(2)*MODULATION
    support = int(np.ceil(12*kt/DW))
    offsets = np.arange(-support, support+1)*DW
    thermal = np.cosh(offsets/(2*kt))**-2
    lockin = np.sqrt(np.maximum(amplitude**2-offsets**2, 0))
    kernel = np.convolve(thermal/thermal.sum(), lockin/lockin.sum())
    center = len(kernel)//2
    half_width = np.interp(kernel[center]/2, kernel[:center+1], np.arange(center, -1, -1)*DW)
    return kernel, 2*half_width


@dataclass(frozen=True)
class Peak:
    energy: float
    height: float
    width: float
    weight: float


def local_peaks(signal, window, resolution):
    """Extract beyond the decision window so peak tracks can cross its edges."""
    inside = abs(ENERGY) <= window
    maximum = max(signal[inside])
    if maximum <= 0:
        return []
    extent = np.flatnonzero(abs(ENERGY) <= window+3*resolution)
    offset = extent[0]
    y = signal[extent]
    idx, p = find_peaks(y, prominence=PROMINENCE*maximum, distance=np.ceil(resolution/DW))
    _, _, low, high = peak_widths(
        y, idx, prominence_data=(p["prominences"], p["left_bases"], p["right_bases"])
    )
    total = np.trapezoid(signal[inside], dx=DW)
    peaks = []
    for j, k in enumerate(idx):
        # A local area at the peak's prominence base, connected to this maximum.
        left, right = p["left_bases"][j], p["right_bases"][j]
        base = max(y[left], y[right])
        a = np.flatnonzero(y[left:k] <= base)[-1]+left
        b = np.flatnonzero(y[k+1:right+1] <= base)[0]+k+1
        x1 = a + (base-y[a])/(y[a+1]-y[a])
        x2 = b - (base-y[b])/(y[b-1]-y[b])
        area = np.trapezoid(np.r_[0., y[a+1:b]-base, 0.],
                            x=np.r_[x1, np.arange(a+1, b), x2])*DW
        # Quadratic maximum inside one common-grid cell.
        center = .5*(y[k-1]-y[k+1])/(y[k-1]-2*y[k]+y[k+1])
        energy = ENERGY[k+offset]+DW*center
        peaks.append(Peak(float(energy), float(y[k]), float(DW*(high[j]-low[j])),
                          float(area/total)))
    return peaks


def assignments(cost, admissible):
    """Maximize admissible links first, then minimize cost."""
    if not cost.size:
        return []
    scale = (min(cost.shape)+1)*(max(cost[admissible], default=0.)+1.)
    row, col = linear_sum_assignment(np.where(admissible, cost, scale))
    return [(int(i), int(j)) for i, j in zip(row, col, strict=True) if admissible[i, j]]


def follow(rows, resolution):
    """Associate by energy and velocity; None denotes an unavailable row."""
    tracks = []
    active = []
    for i, peaks in enumerate(rows):
        if peaks is None:
            active = []
            continue
        active = [k for k in active if i-next(reversed(tracks[k])) <= 2]
        gaps, last, predicted = [], [], []
        for k in active:
            indices = list(tracks[k])[-2:]
            a = indices[-1]
            u = tracks[k][a].energy
            rate = 0. if len(indices) < 2 else (u-tracks[k][indices[0]].energy)/(a-indices[0])
            gaps.append(i-a)
            last.append(u)
            predicted.append(u + (i-a)*np.clip(rate, -resolution, resolution))
        positions = np.array([p.energy for p in peaks])
        gap = np.array(gaps)[:, None]
        recent = abs(np.array(last)[:, None]-positions)
        error = abs(np.array(predicted)[:, None]-positions)
        cost = error + .2*recent + .25*resolution*(gap-1)
        accepted = (recent <= 2.5*resolution*gap) & (error <= 1.75*resolution*gap)
        used = set()
        for a, b in assignments(cost, accepted):
            tracks[active[a]][i] = peaks[b]
            used.add(b)
        for j, peak in enumerate(peaks):
            if j not in used:
                active.append(len(tracks))
                tracks.append({i: peak})
    return tracks


def events(rows, tracks, window, resolution):
    support = {i for i in range(1, len(rows)-2) if all(p is not None for p in rows[i-1:i+3])}
    marks = []
    for i in sorted(support):
        nodes = range(i-1, i+3)
        persisted = {}
        for branch, track in enumerate(tracks):
            peaks = [track.get(k) for k in nodes]
            present = tuple(p is not None for p in peaks)
            if any(p is not None and abs(p.energy) >= window-resolution for p in peaks):
                continue
            common = dict(edge=i, nu_left=GRID[i], nu_right=GRID[i+1], branch=branch)
            if present == (False, False, True, True):
                marks.append(dict(**common, kind="birth", e_after=peaks[2].energy))
            elif present == (True, True, False, False):
                marks.append(dict(**common, kind="death", e_before=peaks[1].energy))
            elif all(present):
                u = np.array([p.energy for p in peaks])
                left, step, right = np.diff(u)
                a, b = step-left, step-right
                if abs(step) >= resolution and abs(a) >= resolution/2 and abs(b) >= resolution/2 and a*b > 0:
                    marks.append(dict(**common, kind="rapid", e_before=u[1], e_after=u[2], change=step))
                persisted[branch] = peaks
        inner = [{k: t[j] for k, t in enumerate(tracks) if j in t and abs(t[j].energy) < window-resolution}
                 for j in nodes]
        if not all(inner):
            continue
        # A persistent pairwise exchange also requires these two peaks to be the leaders.
        for field in ("weight", "height"):
            leaders = [max(p, key=lambda k: getattr(p[k], field)) for p in inner]
            a, b = leaders[1:3]
            if a == b or leaders != [a, a, b, b] or not {a, b} <= persisted.keys():
                continue
            l = np.array([getattr(p, field) for p in persisted[a]])
            r = np.array([getattr(p, field) for p in persisted[b]])
            balance = (l-r)/(l+r)
            change = balance[1]-balance[2]
            if not (min(balance[:2]) > 0 and max(balance[2:]) < 0):
                continue
            if field == "height":
                kind = "height_switch"
            else:
                kind = "exchange" if change >= BALANCE_STEP else "gradual_exchange"
            marks.append(dict(edge=i, nu_left=GRID[i], nu_right=GRID[i+1], kind=kind, branch=a,
                              branch_after=b, e_before=persisted[a][1].energy,
                              e_after=persisted[b][2].energy, change=change))
    return support, marks


def curve_width(signal, window):
    mask = abs(ENERGY) <= window
    e, y = ENERGY[mask], signal[mask]
    mass = np.r_[0., np.cumsum((y[:-1]+y[1:])*DW/2)]
    q10, q90 = np.interp(np.array([.1, .9])*mass[-1], mass, e)
    return float(q90-q10)


def verified_run(root, folder):
    results = atlas.read_json(folder/"results.json")
    for name in ("states.csv", "inputs.json", "run.json"):
        atlas.require(digest(folder/name) == results[name], f"Atlas file changed: {name}")
    run = atlas.read_json(folder/"run.json")
    atlas.require(run["data"] == DATA_ID and run["revision"] == os.environ["STUDY_REVISION"]
                  and run["settings"]["T"] == TEMPERATURE, "Wrong atlas study or data")
    inputs = {}
    paths = atlas.locate(root, run, inputs)
    recorded = atlas.read_json(folder/"inputs.json")
    for name, checksum in inputs.items():
        key = (Path("outputs")/Path(name).relative_to(root)).as_posix()
        atlas.require(recorded[key] == checksum, f"Manifest changed: {name}")
    statuses = {}
    for r in atlas.rows(folder/"states.csv"):
        key = (r["model"], r["level"], float(r["nu"]))
        if key[0] in MODELS and key[1] in LEVELS and key[2] in GRID:
            atlas.require(key not in statuses, f"Duplicate atlas row: {key}")
            statuses[key] = r
    atlas.require(len(statuses) == len(MODELS)*len(LEVELS)*len(GRID), "Incomplete atlas subset")
    return paths, statuses, run, recorded


def load_model(model, level, folder, statuses, root, recorded, sha, params, kernel):
    def checked(name):
        path = folder/name
        key = (Path("outputs")/path.relative_to(root)).as_posix()
        atlas.require(digest(path) == recorded[key], f"Changed atlas input: {path}")
        return path

    atlas.require(checked("params.json").read_text() == params
                  and atlas.read_json(checked("source.json")) == {model+".npz": sha}, folder)
    status = atlas.read_json(checked("status.json"))
    if level == "fp64":
        status = status[level]
    hashes = status.get("hashes", status.get("source"))
    replay = atlas.unique(r for r in atlas.rows(checked("replay.csv")) if r.get("mode", level) == level)
    failures = atlas.unique(status["failures"])
    atlas.require(not replay.keys() & failures.keys()
                  and replay.keys() | failures.keys() == set(atlas.GRID), folder)
    good = []
    for nu in GRID:
        record = statuses[model, level, nu]
        if nu in replay:
            row = replay[nu]
            atlas.require(all(record[k] == row[k] for k in ("model", "released", "declared", "valid", "verified"))
                          and all(float(record[k]) == float(row[k]) for k in ("ds", "dd"))
                          and abs(float(record["charge_error"])-float(row["charge_error"])) < 1.e-8, folder)
        else:
            atlas.require(record["status"] in ("missing", "replay_error")
                          and record["error"] == failures[nu]["error"], folder)
        good.append(record["status"] == "verified")
        atlas.require((record["verified"] == "True") == good[-1], folder)
    h, eta = atlas.STEPS[level]
    native = np.arange(-300., 300.+h, h)

    def broaden(w, af, ac):
        atlas.require(np.array_equal(w, native) and af.shape == ac.shape == w.shape
                      and np.isfinite(af).all() and np.isfinite(ac).all(), folder)
        return np.stack([fftconvolve(np.interp(ENERGY, w, x), kernel, mode="same") for x in (af, ac)])

    stored = {}
    if level in ("cpu", "fp64"):
        for nu in GRID:
            label = f"nu_{nu:+.2f}.npz"
            if label not in hashes:
                continue
            path = folder/level/label
            atlas.require(digest(path) == hashes[label], path)
            with np.load(path, allow_pickle=False) as z:
                atlas.require(str(z["params_json"]) == params and list(z["terms"]) == ["lmf"]
                              and [float(z[k]) for k in ("T", "sample_len", "eta", "eta_s", "gamma_c")]
                              == [TEMPERATURE, 6., eta, 0., 1.], path)
                if nu in replay:
                    atlas.require(str(bool(z["converged"])) == replay[nu]["declared"]
                                  and float(z["mu"]) == float(replay[nu]["mu"]), path)
                g = z["Gloc"]
                stored[nu] = broaden(z["w"], -g[:, 8:].imag.sum(1)/np.pi, -g[:, :8].imag.sum(1)/np.pi)
    else:
        path = folder/"states.npz"
        atlas.require(digest(path) == status["saved"], path)
        with np.load(path, allow_pickle=False) as z:
            w, nu, af, ac = (z[key] for key in ("w", "nu", "af", "ac"))
        atlas.require(list(nu) == list(replay) and len(nu) == len(af) == len(ac), path)
        for i, (n, row) in enumerate(replay.items()):
            atlas.require(int(row["index"]) == i, path)
            if n in GRID:
                stored[n] = broaden(w, af[i], ac[i])
    atlas.require(all(not flag or n in stored for n, flag in zip(GRID, good, strict=True)), folder)
    return [stored.get(n) for n in GRID], good


def run_tracks(spectra, mask, window, resolution):
    signal = [x if ok else None for ok, x in zip(mask, spectra, strict=True)]
    peaks = [None if x is None else local_peaks(x, window, resolution) for x in signal]
    tracks = follow(peaks, resolution)
    support, marks = events(peaks, tracks, window, resolution)
    inside = [None if p is None else [x for x in p if abs(x.energy) < window-resolution] for p in peaks]
    widths = [None if x is None else curve_width(x, window) for x in signal]
    return signal, inside, widths, tracks, support, marks


def location_summary(marks):
    events_ = {m["edge"] for m in marks if m["kind"] in KINDS}
    return " ".join(f"{GRID[i]+.05:.2f}" for i in sorted(events_))


def event_metrics(left, right):
    shared = left[4] & right[4]
    result = dict(support=len(shared))
    for kind in ("union", *KINDS):
        x, y = [sorted({r["edge"] for r in a[5] if r["edge"] in shared and
                        (r["kind"] in KINDS if kind == "union" else r["kind"] == kind)})
                for a in (left, right)]
        delta = abs(np.array(x)[:, None]-np.array(y))
        links = assignments(delta, delta <= 1)
        result.update({kind+"_left": len(x), kind+"_right": len(y),
                       kind+"_matched": len(links),
                       kind+"_exact": sum(delta[i, j] == 0 for i, j in links),
                       kind+"_left_loc": " ".join(f"{GRID[i]+.05:.2f}" for i in x),
                       kind+"_right_loc": " ".join(f"{GRID[i]+.05:.2f}" for i in y)})
    return result


def compare_slices(left, right, window, resolution):
    out = []
    keep = abs(ENERGY) <= window
    for n, one, px, wx, two, py, wy in zip(GRID, *left[:3], *right[:3], strict=True):
        if one is None or two is None:
            continue
        piece = one[keep], two[keep]
        rel = 2*np.linalg.norm(piece[0]-piece[1])/(np.linalg.norm(piece[0])+np.linalg.norm(piece[1]))
        row = dict(nu=n, rel=rel, spectral_width=abs(wx-wy), peak_count_delta=abs(len(px)-len(py)))
        position_x = np.array([p.energy for p in px])
        position_y = np.array([p.energy for p in py])
        delta = abs(position_x[:, None]-position_y)
        links = []
        if delta.size:
            for i, j in assignments(delta, delta <= 2*resolution):
                near_x = np.sort(delta[:, j])
                near_y = np.sort(delta[i])
                if (len(near_x) < 2 or near_x[1]-delta[i, j] >= resolution/2) and (
                        len(near_y) < 2 or near_y[1]-delta[i, j] >= resolution/2):
                    links.append((i, j))
        row.update(linked=len(links), unmatched=len(px)+len(py)-2*len(links))
        for i, j in links:
            a, b = px[i], py[j]
            out.append(dict(**row, e_left=a.energy, e_right=b.energy, e_delta=delta[i, j],
                            width_delta=abs(a.width-b.width), weight_delta=abs(a.weight-b.weight)))
        if not links:
            out.append(row)
    return out


def compare(left, right, window, resolution):
    slices = compare_slices(left, right, window, resolution)
    unique = {r["nu"]: r for r in slices}
    result = dict(nodes=len(unique), peak_pairs=sum(r["linked"] for r in unique.values()),
                  unmatched_peaks=sum(r["unmatched"] for r in unique.values()),
                  changed_peak_counts=sum(r["peak_count_delta"] > 0 for r in unique.values()),
                  **event_metrics(left, right))
    for rows, fields in ((list(unique.values()), ("rel", "spectral_width")),
                         (slices, ("e_delta", "width_delta", "weight_delta"))):
        for field in fields:
            seq = [r[field] for r in rows if field in r]
            if seq:
                result[field+"_median"], result[field+"_p95"], result[field+"_max"] = np.quantile(seq, [.5, .95, 1])
                if field != "rel" and field != "weight_delta":
                    result[field+"_over_resolution"] = int(sum(x >= resolution for x in seq))
    return result, slices


def summarize(labels, result, window, resolution):
    _, peaks, widths, tracks, support, marks = result
    inside = [len(x) for x in peaks if x is not None]
    steps = [abs(t[i].energy-t[i+1].energy) for t in tracks for i in t if i+1 in t
             and max(abs(t[i].energy), abs(t[i+1].energy)) < window-resolution]
    med_width = [p.width for x in peaks if x is not None for p in x]
    width = [x for x in widths if x is not None]
    kinds = Counter(m["kind"] for m in marks)
    return dict(**labels, rows=len(inside), support=len(support), peaks=sum(inside),
                multiple=sum(x >= 2 for x in inside), width_median=np.median(med_width) if med_width else "",
                spectral_width_median=np.median(width) if width else "", steps=len(steps),
                drift_median=np.median(steps) if steps else "", drift_p95=np.quantile(steps, .95) if steps else "",
                displacement_steps=sum(s >= resolution for s in steps),
                intervals=len({m["edge"] for m in marks if m["kind"] in KINDS}),
                locations=location_summary(marks), **{k: kinds[k] for k in (*KINDS, "gradual_exchange", "height_switch")})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--atlas", type=Path, default=Path("outputs/resolution_full02"))
    args = ap.parse_args()
    paths, statuses, manifest, recorded = verified_run(args.root, args.atlas)
    kernel, resolution = stm_kernel()
    args.out.mkdir(parents=True, exist_ok=False)
    json_dump(args.out/"run.json", dict(command=sys.argv, T=TEMPERATURE, lockin_rms=MODULATION,
              resolution=resolution, dw=DW, grid=GRID, controls=PROBES, levels=LEVELS, models=MODELS,
              prominence=PROMINENCE, balance_step=BALANCE_STEP, revision=manifest["revision"],
              data=manifest["data"], atlas_sha=digest(args.atlas/"results.json"),
              source=digest(Path(__file__)), seed=None))
    results, summary, marks, branches, tables, samples = {}, [], [], [], [], []
    for model in MODELS:
        path = data_path()/"theory"/"ipt"/(model+".npz")
        sha = digest(path)
        atlas.require(sha == manifest["settings"]["models"][model], path)
        with np.load(path, allow_pickle=False) as z:
            params = str(z["params_json"])
            atlas.require(float(z["T_K"]) == TEMPERATURE and "mean field lmf" in str(z["solver"]), path)
        for level in LEVELS:
            spectra, good = load_model(model, level, paths[model][level], statuses, args.root,
                                       recorded, sha, params, kernel)
            signals = {cf: [None if x is None else x[0]+cf*x[1] for x in spectra]
                       for cf in {cf for _, cf in PROBES.values()}}
            for probe, (window, cf) in PROBES.items():
                for mask in MASKS:
                    key = (model, level, probe, mask)
                    labels = dict(zip(("model", "level", "probe", "mask"), key, strict=True))
                    result = run_tracks(signals[cf], good if mask == "verified" else [True]*len(GRID),
                                        window, resolution)
                    results[key] = result
                    summary.append(summarize(labels, result, window, resolution))
                    marks.extend(dict(**labels, **r) for r in result[5])
                    branches.extend(dict(**labels, branch=j, nu=GRID[i], **asdict(p),
                                         in_window=abs(p.energy) < window-resolution)
                                    for j, t in enumerate(result[3]) for i, p in t.items())
            print(model, level, sum(good), sum(x is not None for x in spectra), flush=True)
    for probe, (window, _) in PROBES.items():
        for mask in MASKS:
            pairs = [(m, a, m, b) for m in MODELS for a, b in combinations(LEVELS, 2)]
            pairs.extend((CONTROL, l, m, l) for m in MODELS[1:] for l in LEVELS)
            for m, a, n, b in pairs:
                labels = dict(model_left=m, level_left=a, model_right=n, level_right=b, probe=probe, mask=mask)
                record, per_slice = compare(results[m, a, probe, mask], results[n, b, probe, mask],
                                            window, resolution)
                tables.append(dict(**labels, **record))
                if probe == "f36":
                    samples.extend(dict(**labels, **r) for r in per_slice)
    status_table = [r | {"saved": results[m, l, "f36", "saved"][0][GRID.index(n)] is not None}
                    for (m, l, n), r in statuses.items()]
    for name, records in (("states", status_table), ("tracks", branches), ("events", marks),
                          ("summary", summary), ("pairs", tables), ("samples", samples)):
        atlas.write(args.out/(name+".csv"), records)
    json_dump(args.out/"results.json", {p.name: digest(p) for p in sorted(args.out.iterdir())})


if __name__ == "__main__":
    main()
