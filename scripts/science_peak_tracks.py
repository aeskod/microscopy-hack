"""Calibrate and evaluate peak tracking on fixed disjoint control sets and Wong A."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import resource
import shlex
import sys
from time import perf_counter

import matplotlib
import numpy as np
import scipy

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from cascade_science.experiment import BIAS, NU
from cascade_science.fit import wong_on_grid
from cascade_science.peak_tracks import analyze, pair_indices
from cascade_science.peak_tracks_controls import KINDS, NOISE, summarize, trials, tune


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, values):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(values, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def controls(output, methods, seed, repeats):
    table = list(trials(seed, repeats, methods, review=True))
    write_csv(output / "trials.csv", table)
    summary = []
    for name in dict.fromkeys(r["method"] for r in table):
        rows = [r for r in table if r["method"] == name]
        groups = {"all": rows, "interior": [r for r in rows if r["kind"] != "jump_edge"],
                  "negative": [r for r in rows if not r["truth"]],
                  "without_twins": [r for r in rows if r["kind"] != "replacement"]}
        for kind in KINDS:
            groups[kind] = [r for r in rows if r["kind"] == kind]
        for noise in NOISE:
            groups[f"noise_{noise}"] = [r for r in rows if r["noise"] == noise]
        for key, subset in groups.items():
            summary.append(dict(method=name, group=key, **summarize(subset)))
    write_csv(output / "metrics.csv", summary)
    return [r for r in summary if r["group"] == "all"]


def load_maps(files):
    maps, margins, native = {}, {}, []
    extended = np.arange(-55., 56.)
    for panel in ("low", "high"):
        with np.load(files[panel], allow_pickle=False) as src:
            y = wong_on_grid(src, NU, extended)["didv"]
            valid = np.isfinite(y).all(axis=1)
            if not valid.any() or not np.array_equal(valid, np.arange(len(NU)) < valid.sum()):
                raise ValueError("Expected a contiguous prefix of the comparison grid")
            margins[panel] = y[valid]
            maps[panel] = y[valid][:, abs(extended) <= 36]
            if panel == "low":
                for gate in (-16, -15):
                    row = src["didv"][:, src["gate"] == gate].ravel()
                    j = np.argmax(np.where(abs(src["bias"]) <= 36, row, -np.inf))
                    native.append(dict(gate_v=gate, bias_mv=float(src["bias"][j]),
                                       didv_ns=float(row[j])))
    with np.load(files["prediction"], allow_pickle=False) as fit:
        for name, expected in (("nu", NU), ("bias", BIAS), ("low_both_experiment", maps["low"])):
            np.testing.assert_allclose(fit[name], expected, rtol=0, atol=1e-10)
        maps["prediction"] = fit["low_both_prediction"]
        if maps["prediction"].shape != maps["low"].shape or not fit["low_both_mask"].all():
            raise ValueError("Unexpected prediction shape or mask")
    return maps, margins, extended, native


def describe(panel, y, methods):
    analyses = {key: analyze(y, settings) for key, settings in methods.items()}
    tracks, flags = [], []
    for name, (_, peaks, links) in analyses.items():
        if name == "argmax":
            continue
        for i, indices in enumerate(peaks):
            prev = {v: k for k, v in links[i - 1].items()} if i else {}
            nxt = links[i] if i < len(links) else {}
            for j in indices:
                tracks.append(dict(panel=panel, method=name, nu=NU[i], bias_mv=BIAS[j],
                                   didv_ns=y[i, j], prev_mv=BIAS[prev[j]] if j in prev else None,
                                   next_mv=BIAS[nxt[j]] if j in nxt else None))
    for r in analyses["argmax"][0]:
        i, a, b = r.index, r.before, r.after
        row = dict(panel=panel, index=i, nu_left=NU[i], nu_right=NU[i + 1],
                   left_mv=BIAS[a], right_mv=BIAS[b], delta_mv=BIAS[b] - BIAS[a],
                   left_ns=y[i, a], right_ns=y[i + 1, b], candidate=r.candidate)
        for name, (rows, _, _) in analyses.items():
            row[name] = rows[i].label
        flags.append(row)
    return tracks, flags


def comparisons(flags, methods):
    rows = []
    for panel in ("low", "high"):
        for name in methods:
            observed = [r["index"] for r in flags if r["panel"] == panel and r[name] == "jump"]
            n = sum(r["panel"] == panel for r in flags)
            model = [r["index"] for r in flags if r["panel"] == "prediction"
                     and r["index"] < n and r[name] == "jump"]
            pairs = dict(pair_indices(observed, model))
            unmatched = [j for j in model if j not in pairs.values()]
            entries = [(i, pairs.get(i)) for i in observed] + [(None, j) for j in unmatched]
            for i, j in entries or [(None, None)]:
                rows.append(dict(panel=panel, method=name, observed=len(observed),
                                 predicted=len(model), matched=len(pairs),
                                 observed_left=NU[i] if i is not None else None,
                                 predicted_left=NU[j] if j is not None else None,
                                 delta_columns=j - i if i is not None and j is not None else None))
    return rows


def run_wong(output, files, methods):
    maps, margins, extended, native = load_maps(files)
    tracks, flags, edges = [], [], []
    for panel, y in maps.items():
        details, labels = describe(panel, y, methods)
        tracks.extend(details)
        flags.extend(labels)
        if panel == "prediction":
            continue
        for r in labels:
            if not r["candidate"]:
                continue
            for i in (r["index"], r["index"] + 1):
                row = margins[panel][i]
                for limit in (36, 40, 45, 55):
                    j = np.argmax(np.where(abs(extended) <= limit, row, -np.inf))
                    edges.append(dict(panel=panel, transition=r["nu_left"], nu=NU[i],
                                      window_mv=limit, max_mv=extended[j], max_ns=row[j],
                                      minus37_ns=row[18], minus36_ns=row[19], minus35_ns=row[20],
                                      plus35_ns=row[-21], plus36_ns=row[-20], plus37_ns=row[-19]))
    write_csv(output / "tracks.csv", tracks)
    write_csv(output / "flags.csv", flags)
    write_csv(output / "events.csv", [r for r in flags if r["candidate"]])
    write_csv(output / "windows.csv", edges)
    write_csv(output / "matches.csv", comparisons(flags, methods))
    np.savez_compressed(output / "spectra.npz", bias=extended, nu=NU, **margins,
                        prediction=maps["prediction"])
    summary = {panel: {key: Counter(r[key] for r in flags if r["panel"] == panel)
                       for key in methods} for panel in maps}
    return dict(native_low=native, counts=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=Path, default=Path("outputs/science/wong_fits.npz"))
    parser.add_argument("--tune-seed", type=int, default=2026121501)
    parser.add_argument("--test-seed", type=int, default=2026121502)
    parser.add_argument("--tune-repeats", type=int, default=24)
    parser.add_argument("--test-repeats", type=int, default=240)
    args = parser.parse_args()
    root = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
    if not root.is_absolute() or not root.is_dir() or args.output.resolve().is_relative_to(root.resolve()):
        parser.error("Set an absolute data directory and choose output outside it")
    if (args.tune_seed == args.test_seed or min(args.tune_seed, args.test_seed) < 0
            or min(args.tune_repeats, args.test_repeats) < 1):
        parser.error("Use disjoint nonnegative seeds and positive repeat counts")
    files = {p: root / f"experiment/wong2020/fig1c_{p}_res.npz" for p in ("low", "high")}
    files["prediction"] = args.fit
    modules = ["__init__", "experiment", "fit", "forward", "overlap", "pseudo",
               "peak_tracks", "peak_tracks_controls"]
    sources = [PROJECT / f"src/cascade_science/{s}.py" for s in modules] + [Path(__file__).resolve()]
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    settings, table = tune(args.tune_seed, args.tune_repeats)
    report = dict(command=shlex.join([sys.executable, *sys.argv]), python=platform.python_version(),
                  platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                  matplotlib=matplotlib.__version__, source_sha256={str(p.relative_to(PROJECT)): digest(p)
                                                                  for p in sources},
                  inputs={k: dict(path=str(p), sha256=digest(p)) for k, p in files.items()},
                  tune_seed=args.tune_seed, test_seed=args.test_seed, tune_repeats=args.tune_repeats,
                  test_repeats=args.test_repeats, tune_seconds=perf_counter() - start,
                  methods={k: asdict(s) if s else None for k, s in settings.items()})
    write_json(output / "calibration.json", dict(**report, search=table))
    print("Frozen", report["methods"], flush=True)
    report["controls"] = controls(output, settings, args.test_seed, args.test_repeats)
    report["wong"] = run_wong(output, files, settings)
    report.update(seconds=perf_counter() - start,
                  max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write_json(output / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
