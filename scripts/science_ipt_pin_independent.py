"""Track Fermi-level DOS ridges and compare blind spectral resets in THF."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve, find_peaks

import science_ipt_observable_bank
import science_ipt_stm
from science_ipt_observable_bank import INSTRUMENTS, fwhm
from science_ipt_stm import kernel

CONTROL = "th1.06_xi10_eps6"
LEVELS = ("cpu", "quarter", "eighth")
QMC = "theory/qmc/cascade_plot_2/aw_tot.dat"
TOL = 0.100001


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_qmc(path):
    raw = np.loadtxt(path)
    x = np.unique(raw[:, 0]) - 12
    w = np.unique(raw[:, 1])
    y = raw.reshape(len(x), len(w), 3)
    y = y[np.argsort(y[:, 0, 0])]
    if not (np.allclose(y[:, :, 0], x[:, None] + 12)
            and np.allclose(y[:, :, 1], w[None, :])
            and np.all(np.diff(w) == 0.5) and np.isfinite(y).all()):
        raise ValueError("Wrong QMC layout")
    grid = np.linspace(-4, 4, 321)
    if len(x) < len(grid) or np.max(np.diff(x)) >= .045:
        raise ValueError("QMC filling coverage")
    # Use the authors' measured occupation rather than assuming exact targets.
    keep = (grid >= 0) & (grid <= 3.800001)
    values = np.stack([np.interp(grid[keep], x, col) for col in y[:, :, 2].T], axis=1)
    return grid[keep], w, values, len(x)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2], strict=True)


def ridge_tracks(w, y, valid, dx, prominence):
    tracks = []
    previous = []
    use = abs(w) <= 18
    w = w[use]
    for i, row in enumerate(y[:, use]):
        if not valid[i]:
            previous = []
            continue
        peaks, _ = find_peaks(row, prominence=prominence*np.ptp(row))
        # Refine the center to sub-bin accuracy by parabolic interpolation.
        height = row[peaks]
        left, right = row[peaks - 1], row[peaks + 1]
        curvature = left - 2*height + right
        shifts = np.divide((left-right)/2, curvature, out=np.zeros(len(peaks)),
                           where=curvature != 0)
        energies = w[peaks] + (w[1] - w[0])*shifts
        current = [None]*len(energies)
        if previous and len(energies):
            distance = abs(np.array([tracks[j][-1][1] for j in previous])[:, None] - energies)
            limit = 8*dx/.1
            old, new = linear_sum_assignment(np.where(distance <= limit, distance, 1000.))
            for a, b in zip(old, new, strict=True):
                if distance[a, b] <= limit:
                    current[b] = previous[a]
        for j, energy in enumerate(energies):
            if current[j] is None:
                current[j] = len(tracks)
                tracks.append([])
            tracks[current[j]].append((i, float(energy)))
        previous = current
    return tracks


def pinning(x, valid, tracks, limit):
    dx = x[1]-x[0]
    spans = []
    covered = np.zeros(len(x)-1, bool)
    for track in tracks:
        ids = np.asarray([i for i, _ in track])
        for start, stop in runs(np.abs([e for _, e in track]) <= limit):
            i, j = ids[start], ids[stop-1]
            if x[j]-x[i] < .2-1e-8:
                continue
            covered[i:j] = True
            spans.append(dict(start=x[i], end=x[j], duration=x[j]-x[i],
                              censored_start=bool(i == 0 or not valid[i-1]),
                              censored_end=bool(j == len(x)-1 or not valid[j+1])))
    return dict(spans=sorted(spans, key=lambda z: z["start"]),
                longest=max((z["duration"] for z in spans), default=0.),
                total=dx*int(covered.sum()),
                valid_width=dx*int(np.sum(valid[:-1] & valid[1:])))


def resets(x, w, y, valid, width, prominence):
    dx = x[1]-x[0]
    half = int(round(.1/dx))
    use = abs(w) <= width
    y = np.maximum(y[:, use], 0.)
    area = y.sum(axis=1)
    if np.any(area[valid] <= 0):
        raise ValueError("Nonpositive spectral area")
    y[valid] /= area[valid, None]
    edge = (x[:-1] + x[1:])/2
    scores = np.full(len(edge), np.nan)
    for i in range(half-1, len(edge)-half+1):
        left, right = slice(i-half+1, i+1), slice(i+1, i+half+1)
        if valid[left].all() and valid[right].all():
            scores[i] = .5*np.abs(y[left].mean(axis=0) - y[right].mean(axis=0)).sum()
    peaks = []
    for start, stop in runs(np.isfinite(scores)):
        ids, properties = find_peaks(scores[start:stop], prominence=prominence,
                                     distance=max(1, int(np.ceil(.25/dx-1e-8))))
        peaks.extend(dict(x=edge[start+i], score=scores[start+i], prominence=p)
                     for i, p in zip(ids, properties["prominences"], strict=True))
    return peaks, scores


def analyze(x, w, y, valid):
    if y.shape != (len(x), len(w)) or not np.isfinite(y[valid]).all():
        raise ValueError("Invalid spectral shape or mask")
    tracks = ridge_tracks(w, y, valid, x[1]-x[0], .05)
    pins = {str(e): pinning(x, valid, tracks, e) for e in (2., 2.5, 3.5)}
    for p in (.04, .08):
        sensitivity = ridge_tracks(w, y, valid, x[1]-x[0], p)
        pins[f"prom{p}"] = pinning(x, valid, sensitivity, 2.5)
    events = {}
    for width, p, key in ((30, .015, "base"), (24, .015, "narrow"), (30, .025, "strict")):
        peaks, _ = resets(x, w, y, valid, width, p)
        events[key] = peaks
    return dict(pin=pins, resets=events, count_valid=int(valid.sum()))


def stable(a, b, mode="base"):
    xx = [r["x"] for r in a["resets"][mode]]
    yy = [r["x"] for r in b["resets"][mode]]
    return [x for x in xx if any(abs(x-y) <= TOL for y in yy)]


def compare(a, b):
    result = dict(ipt=a, qmc=b)
    if len(a) != len(b) or len(a) < 3:
        return result | dict(test="count" if len(a) != len(b) else "insufficient")
    shifts = np.asarray(b)-a
    offset = float(np.median(shifts))
    baseline = np.max(abs(shifts))
    errors = [abs(s-np.median(np.delete(shifts, i))) for i, s in enumerate(shifts)]
    return result | dict(test="pass" if max(errors) <= TOL else "shift",
                         shifts=shifts.tolist(), offset=offset,
                         max_prediction_error=max(errors), max_baseline_error=baseline)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--instruments", type=Path, default=Path("outputs/instruments"))
    args = ap.parse_args()
    args.out.mkdir()
    model_path = args.instruments/"models.csv"
    with model_path.open() as stream:
        models = {r["name"]: r for r in csv.DictReader(stream)}
    if len(models) != 86 or CONTROL not in models:
        raise ValueError("An incomplete IPT atlas")
    path = args.data/QMC
    x, w, y, n_source = load_qmc(path)
    hashes = {str(p): sha(p) for p in (path, model_path,
              path.with_name("README"), path.parent.parent/"README.md",
              path.parent.parent/"for_ai.pdf", Path(__file__),
              Path(science_ipt_observable_bank.__file__), Path(science_ipt_stm.__file__))}
    x_common = np.round(x[::4], 8)
    qmc_maps = {name: fftconvolve(y, kernel(.5, *settings)[None, :], axes=1, mode="same")
                for name, settings in INSTRUMENTS.items()}
    qmc_maps["raw"] = y
    qmc_fine = {key: analyze(x, w, v, np.ones(len(x), bool))
                for key, v in qmc_maps.items()}
    qmc_coarse = {key: analyze(x_common, w, v[::4], np.ones(len(x_common), bool))
                  for key, v in qmc_maps.items()}
    paired_qmc = {}
    rows = []
    details = {}
    for level in LEVELS:
        for name, params in models.items():
            path = args.instruments/level/(name+".npz")
            hashes[str(path)] = sha(path)
            with np.load(path, allow_pickle=False) as z:
                nu, energy, valid = z["nu"], z["w"], z["verified"]
                if str(z["model"]) != name or str(z["level"]) != level or float(z["T"]) != 11.6:
                    raise ValueError(f"Wrong IPT metadata in {path}")
                if not np.array_equal(nu, x_common) or np.any(valid & ~z["present"]):
                    raise ValueError(f"Wrong IPT filling or mask in {path}")
                channels = {"sum": (1., 1.)}
                if name == CONTROL:
                    channels.update(f=(1., 0.), weak_c=(1., .1))
                responses = {
                    (channel, key): analyze(nu, energy, np.einsum("nce,c->ne", z[key], weights), valid)
                    for key in INSTRUMENTS for channel, weights in channels.items()
                }
            mask = valid.tobytes()
            if mask not in paired_qmc:
                paired_qmc[mask] = {key: analyze(nu, w, v[::4], valid)
                                    for key, v in qmc_maps.items() if key != "raw"}
            reference = paired_qmc[mask]
            for channel in channels:
                p116, p6 = responses[channel, "p116"], responses[channel, "p6"]
                row = dict(level=level, model=name, channel=channel, nvalid=int(valid.sum()),
                           missing=nu[~valid].tolist(),
                           theta=float(params["theta"]), eps=float(params["eps"]),
                           w0w1=float(params["w0w1"]),
                           pin_p116=p116["pin"]["2.5"]["total"],
                           pin_p6=p6["pin"]["2.5"]["total"],
                           qmc_pin_p116=reference["p116"]["pin"]["2.5"]["total"],
                           qmc_pin_p6=reference["p6"]["pin"]["2.5"]["total"])
                for mode in ("base", "narrow", "strict"):
                    row[mode] = compare(stable(p116, p6, mode),
                                        stable(reference["p116"], reference["p6"], mode))
                rows.append(row)
            if name == CONTROL:
                details[level] = dict(responses={f"{c}_{p}": val for (c, p), val in responses.items()},
                                      qmc=reference)
    save(args.out/"results.json", dict(qmc_fine=qmc_fine, qmc_coarse=qmc_coarse,
                                     control=details, ipt=rows,
                                     qmc_source_rows=n_source))
    save(args.out/"inputs.json", hashes)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    save(args.out/"run.json", dict(
        python=platform.python_version(), host=platform.node(), seed=None,
        source_root=str(Path.cwd()), code_commit=git.stdout.strip() if git.returncode == 0 else None,
        p116_fwhm=fwhm(*INSTRUMENTS["p116"]), p6_fwhm=fwhm(*INSTRUMENTS["p6"]),
    ))


if __name__ == "__main__":
    main()
