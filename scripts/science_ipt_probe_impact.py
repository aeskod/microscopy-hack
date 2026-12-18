"""Swap theory spectra in the unchanged Cascade Hunters probe matcher."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import cascade_hunters as ch
from cascade_hunters._pseudoexp import Grid, make_pseudo
from cascade_hunters.baseline import prep
from cascade_hunters.io import data_dir, mirrored
import numpy as np
import scipy

from cascade_matcher import Calibration, Matcher
from cascade_matcher.benchmark import PARAMETERS, _case_result, _report, dev_cases, synthetic_cases
from cascade_matcher.physical import PhysicalSearch
from scripts.science_ipt_resolution_atlas import GRID, STEPS, locate, read_json, require, rows, unique
from scripts.science_ipt_runs import DATA_ID, KB, json_dump

N_CASES = 60
N_CANDIDATES = 86
N_PUBLISHED = 3444
ENERGY = np.arange(-1200, 1201) / 4
FINE_STEP = 1 / 64
PREFILTER = .5
SEED = 2026121601
CHECKPOINTS = {nu: f"nu_{nu:+.2f}.npz" for nu in GRID}
MODES = {
    "archive_raw": ("archive", "raw"),
    "archive_identity": ("archive", "direct"),
    "archive_matched": ("archive", "matched"),
    **{name: (name, "matched") for name in STEPS},
    "archive_bad_axis": ("archive", "bad_axis"),
    "archive_neutral": ("archive", "neutral"),
    "eighth_neutral": ("eighth", "neutral"),
    "archive_attained": ("archive", "attained"),
    "eighth_attained": ("eighth", "attained"),
    "narrow_attained": ("narrow", "attained"),
    "eighth_verified": ("eighth", "verified"),
    "narrow_verified": ("narrow", "verified"),
    "eighth_direct": ("eighth", "direct"),
    "narrow_direct": ("narrow", "direct"),
}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def confirm(path, manifest):
    sha = digest(path)
    require(sha == manifest.get(str(path)), f"Unexpected input {path}")
    return sha


def prefilter_kernel(step):
    """Evaluate a shared fine-grid Gaussian against piecewise-linear input."""
    stride = round(step / FINE_STEP)
    require(step == stride * FINE_STEP, f"Unexpected energy step {step}")
    radius = round(6 * PREFILTER / FINE_STEP)
    x = np.arange(-radius, radius + 1)
    weight = np.exp(-.5 * (x * FINE_STEP / PREFILTER)**2)
    lo, rem = np.divmod(x, stride)
    correction = rem / stride
    span = (-lo[0], lo[-1] + 1)
    kernel = np.zeros(sum(span) + 1)
    np.add.at(kernel, lo + span[0], weight * (1 - correction))
    np.add.at(kernel, lo + span[0] + 1, weight * correction)
    if len(kernel) % 2 == 0:
        require(kernel[-1] == 0, "Asymmetric prefilter support")
        kernel = kernel[:-1]
    return kernel / kernel.sum()


def match_resolution(w, values, step, *, smooth=True):
    require(np.array_equal(w, np.arange(-300, 300 + step, step)), "Unexpected energy grid")
    require(values.ndim == 3 and values.shape[0] == 2 and values.shape[-1] == len(w)
            and np.isfinite(values).all(), "Invalid spectra")
    if smooth:
        from scipy.signal import fftconvolve

        values = fftconvolve(values, prefilter_kernel(step)[None, None, :], mode="same", axes=-1)
    stride = round(.25 / step)
    require(np.array_equal(w[::stride], ENERGY), "Non-nested grid")
    return np.ascontiguousarray(values[..., ::stride])


def attained_axis(nominal, reached):
    """Keep exact endpoints and drop coordinate moves that cross their original cells."""
    require(nominal[0] == 0 and len(nominal) >= 3 and len(nominal) == len(reached)
            and np.all(np.diff(nominal) > 0) and np.isfinite(reached).all(), "Invalid filling grid")
    mid = (nominal[:-1] + nominal[1:]) / 2
    take = (mid[:-1] < reached[1:-1]) & (reached[1:-1] < mid[1:])
    axis = nominal.copy()
    axis[1:-1] = np.where(take, reached[1:-1], nominal[1:-1])
    require(np.all(np.diff(axis) > 0), "Nonmonotone attained grid")
    return axis, int(np.count_nonzero(~take))


def read_atlas(path, archive_hashes):
    run, manifest = (read_json(path / name) for name in ("run.json", "inputs.json"))
    require(run["settings"]["models"] == archive_hashes and run["data"] == DATA_ID
            and run["revision"] == os.environ["STUDY_REVISION"]
            and run["settings"]["steps"] == {name: list(pair) for name, pair in STEPS.items()}, path)
    current, files = {}, read_json(path / "results.json")
    confirm(path / "states.csv", {str(path / "states.csv"): files["states.csv"]})
    require(digest(path / "inputs.json") == files["inputs.json"] and digest(path / "run.json") == files["run.json"],
            path)
    folders = locate(path.parent, run, current)
    require(all(manifest.get(file) == sha for file, sha in current.items()), "Atlas run path changed")
    state_rows = defaultdict(dict)
    with (path / "states.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            model, level, nu = row["model"], row["level"], float(row["nu"])
            require(model in folders and level in STEPS and nu in GRID, "Unknown atlas key")
            table = state_rows[model, level]
            require(nu not in table, "Duplicate atlas key")
            table[nu] = {key: row[key] for key in ("released", "attained", "status", "declared", "valid", "verified")}
    require(len(state_rows) == len(folders) * len(STEPS)
            and all(set(table) == set(GRID) for table in state_rows.values()), "Incomplete atlas")
    return folders, state_rows, manifest


def read_archive(name):
    path = data_dir() / "theory/ipt" / f"{name}.npz"
    with np.load(path, allow_pickle=False) as data:
        exact = data["nu"]
        params = str(data["params_json"])
    plain = ch.load_theory(name, mirror=False)
    require(plain.nu[0] == 0 and set(plain.nu) <= set(GRID) and np.all(np.diff(plain.nu) > 0)
            and np.array_equal(plain.w, ENERGY) and np.max(abs(exact - plain.nu)) < 1e-4, path)
    return replace(plain, meta={"name": name}), exact, params


def spectra(folder, level, archive, params, archive_hash, atlas_rows, manifest, stats, *, verified):
    """Read one complete, hash-checked series for this exact release model."""
    for file in ("source.json", "status.json", "params.json", "replay.csv"):
        confirm(folder / file, manifest)
    source = {folder.name + ".npz": archive_hash}
    require((folder / "params.json").read_text() == params and read_json(folder / "source.json") == source,
            folder)
    status = read_json(folder / "status.json")
    if level == "fp64":
        status = status[level]
    table = unique(r for r in rows(folder / "replay.csv") if r.get("mode", level) == level)
    failures = unique(status["failures"])
    require(not table.keys() & failures.keys() and table.keys() | failures.keys() == set(GRID), folder)
    require(all(row["model"] == folder.name and row["released"] == str(nu in archive.nu)
                for nu, row in table.items()), folder)
    step, eta = STEPS[level]
    w = np.arange(-300, 300 + step, step)
    use = {}
    for i, nu in enumerate(archive.nu):
        record = atlas_rows[nu]
        require(record["released"] == "True" and bool(record["attained"]) == (nu in table), folder)
        stats[record["status"]] += 1
        if nu in table:
            require(all(record[k] == table[nu][k] for k in ("declared", "valid", "verified")), folder)
            if not verified or record["verified"] == "True":
                use[nu] = i
    stats["replacement"] += len(use)
    stats["fallback"] += len(archive.nu) - len(use)
    indices = list(use.values())
    reached = np.array([float(atlas_rows[nu]["attained"]) for nu in use])
    if level in ("cpu", "fp64"):
        native = np.zeros((2, len(use), len(w)))
        for i, nu in enumerate(use):
            filename = CHECKPOINTS[nu]
            path = folder / level / filename
            require(digest(path) == status["hashes"][filename], path)
            with np.load(path, allow_pickle=False) as z:
                require(str(z["params_json"]) == params and np.array_equal(z["w"], w)
                        and z["terms"].tolist() == ["lmf"]
                        and [float(z[k]) for k in ("T", "sample_len", "eta", "eta_s", "gamma_c")]
                        == [11.6, 6., eta, 0., 1.], path)
                g = z["Gloc"]
                require(g.shape == (len(w), 12), path)
                native[:, i] = -np.stack((g[:, 8:].imag.sum(1), g[:, :8].imag.sum(1))) / np.pi
    else:
        path = folder / "states.npz"
        require(digest(path) == status["saved"], path)
        with np.load(path, allow_pickle=False) as z:
            require(np.array_equal(z["w"], w) and list(z["nu"]) == list(table), path)
            require(all(int(row["index"]) == i for i, row in enumerate(table.values())), path)
            pos = [int(table[nu]["index"]) for nu in use]
            native = np.stack((z["af"][pos], z["ac"][pos]))
    fd = .5 * (1 - np.tanh(.5 * w / (11.6 * KB)))
    calculated = 2 * step * (native.sum(axis=0) @ fd) + 16 / (np.pi * w[-1]) - 12
    require(np.allclose(calculated, reached, atol=1e-8, rtol=0), f"Spectra disagree with atlas {folder}")
    return w, native, indices, reached


def build_library(names, archive_hashes, level, treatment, atlas):
    cascades, coverage, neutrality = {}, Counter(), []
    folders, state_rows, manifest = atlas
    for name in names:
        archive, reached, params = read_archive(name)
        smooth = treatment not in {"raw", "direct"}
        final = match_resolution(archive.w, np.stack((archive.Af, archive.Ac)), .25, smooth=smooth)
        if level != "archive":
            w, native, indices, attained = spectra(folders[name][level], level, archive, params,
                                                   archive_hashes[name], state_rows[name, level], manifest,
                                                   coverage, verified=(treatment == "verified"))
            if indices:
                final[:, indices] = match_resolution(w, native, STEPS[level][0], smooth=smooth)
                reached[indices] = attained
        if treatment == "bad_axis":
            final[:, 1:] = final[:, :-1]
        normal = np.linalg.norm(final[:, 0], axis=-1)
        neutrality.append(np.linalg.norm(final[:, 0] - final[:, 0, ::-1], axis=-1) / normal)
        if treatment == "neutral":
            final[:, 0] = .5 * (final[:, 0] + final[:, 0, ::-1])
        nu = archive.nu
        if treatment == "attained":
            nu, rejected = attained_axis(nu, reached)
            coverage["rejected_attained"] += rejected
            coverage["changed_attained"] += int(np.count_nonzero(nu != archive.nu))
        coverage["published_rows"] += len(archive.nu)
        cascade = mirrored(replace(archive, nu=nu, Af=final[0], Ac=final[1]))
        reference = mirrored(archive)
        require(cascade.nu.shape == reference.nu.shape and np.array_equal(cascade.nu[[0, -1]], reference.nu[[0, -1]])
                and (treatment == "attained" or np.array_equal(cascade.nu, reference.nu)), name)
        cascades[name] = cascade
    require(len(cascades) == N_CANDIDATES and coverage["published_rows"] == N_PUBLISHED, "Incomplete bank")
    return cascades, dict(coverage), np.quantile(neutrality, [0, .5, .95, 1], axis=0).tolist()


def fixed_calibration(matcher, cascades, case):
    """Render every template at the known synthetic settings and score squared shape error."""
    grid = Grid(case.sample["bias"], case.sample["gate"])
    observed = prep(case.sample["didv"], grid.bias)
    variance = np.mean((observed - 1)**2)
    ranked = []
    for name, cascade in cascades.items():
        rendered = make_pseudo(cascade, case.nuisance, grid, max_nu_gap=.152,
                               clip_gate=False, noise=False)
        pred = prep(rendered["didv"], grid.bias)
        score = 1 - np.mean((observed - pred)**2) / variance
        ranked.append(matcher._candidate(name, score, Calibration()))
    return sorted(ranked, key=lambda row: row.score, reverse=True)


def details(case, ranked, labels):
    require(len(ranked) == N_CANDIDATES and set(c.name for c in ranked) == labels.keys()
            and all(np.isfinite(c.score) for c in ranked), case.id)
    summary = _case_result(case, ranked, labels)
    summary.update(truth_score=next(c.score for c in ranked if c.name == case.answer["cascade"]))
    return summary, [[c.name, c.score] for c in ranked]


def summarize(cases, elapsed):
    summary = _report(cases, elapsed)
    for dimension in PARAMETERS:
        summary["by_true_" + dimension] = {}
        for value in sorted({r["truth"][dimension] for r in cases}):
            group = [r for r in cases if r["truth"][dimension] == value]
            summary["by_true_" + dimension][value] = dict(n=len(group), exact=sum(r["exact"] for r in group),
                near=sum(r["near"] for r in group),
                mean_absolute_error={key: np.mean([r["absolute_error"][key] for r in group]) for key in PARAMETERS})
    summary["gaps"] = {field: np.quantile([r[field] for r in cases], [0, .05, .5, .95, 1]).tolist()
                       for field in ("score_gap", "near_score_gap")}
    return summary


def comparison(ref, current):
    pairs = list(zip(ref["cases"], current["cases"], strict=True))
    require(all(a["id"] == b["id"] for a, b in pairs), "Unpaired cases")
    out = dict(weighted_delta=current["overall"]["weighted_score"] - ref["overall"]["weighted_score"])
    out["switches"] = {key: sum(a["prediction"][key] != b["prediction"][key] for a, b in pairs)
                       for key in ("cascade", *PARAMETERS)}
    for field in ("exact", "near"):
        out[field + "_gains"] = [a["id"] for a, b in pairs if not a[field] and b[field]]
        out[field + "_losses"] = [a["id"] for a, b in pairs if a[field] and not b[field]]
    out["changed"] = [dict(id=a["id"], old=a["prediction"], new=b["prediction"], truth=a["truth"],
                          old_gap=a["score_gap"], new_gap=b["score_gap"])
                      for a, b in pairs if a["prediction"] != b["prediction"]]
    return out


def score_library(matcher, dev, synthetic, cascades, labels):
    start = perf_counter()
    dev_rows, ranking = [], {}
    matcher._physical.template_sets.clear()
    for i, case in enumerate(dev, 1):
        ranked = matcher.rank(case.sample, method="probe")
        result, ranking[case.id] = details(case, ranked, labels)
        dev_rows.append(result)
        if i % 10 == 0:
            print(f"  dev {i}/{len(dev)} ({perf_counter() - start:.1f} s)", flush=True)
    run = {"probe": summarize(dev_rows, perf_counter() - start), "probe_scores": ranking}
    if synthetic:
        start = perf_counter()
        independent = [details(case, fixed_calibration(matcher, cascades, case), labels) for case in synthetic]
        run["synthetic"] = summarize([x[0] for x in independent], perf_counter() - start)
        run["synthetic_scores"] = {x[0]["id"]: x[1] for x in independent}
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--atlas", type=Path, default=Path("outputs/resolution_full02"))
    parser.add_argument("--mode", choices=MODES, action="append", help="Repeat to select variants; default is all")
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--compare", type=Path, action="append", default=[],
                        help="Repeat to read completed modes from earlier runs")
    args = parser.parse_args(argv)
    modes = args.mode or list(MODES)
    require(len(modes) == len(set(modes)), "Duplicate variant")
    require(not args.output.resolve().is_relative_to(data_dir().resolve()), "Write results outside source data")
    args.output.mkdir(parents=True, exist_ok=False)
    matcher = Matcher()
    labels = {r["name"]: {k: r[k] for k in PARAMETERS} for r in matcher.baseline.index}
    require(len(labels) == N_CANDIDATES and len({tuple(x.values()) for x in labels.values()}) == N_CANDIDATES,
            "Expected all unique labels")
    dev = list(dev_cases())
    require(len(dev) == N_CASES and all(labels[x.answer["cascade"]] == {k: x.answer[k] for k in PARAMETERS}
                                       for x in dev), "Mismatched dev labels")
    synthetic = [] if args.skip_synthetic else list(synthetic_cases(matcher.baseline, seed=SEED, repeats=1))
    hashes = {name: digest(data_dir() / "theory/ipt" / f"{name}.npz") for name in matcher.names}
    atlas = read_atlas(args.atlas, hashes)
    inputs = {"archive": hashes, "theory_index": digest(data_dir() / "theory/ipt/index.csv"),
              "dev_answers": digest(data_dir() / "pseudo/dev/answers.csv"),
              "atlas": {name: digest(args.atlas / name) for name in ("run.json", "inputs.json", "results.json")},
              "dev": {x.id: {key: digest(data_dir() / "pseudo/dev" / x.id / (key + ".npy"))
                             for key in x.sample} for x in dev}}
    provenance = {"matcher": Path(sys.modules[Matcher.__module__].__file__),
                  "physical": Path(sys.modules[PhysicalSearch.__module__].__file__)}
    for name in ("baseline", "io", "score", "_pseudoexp", "_pseudo_set"):
        provenance[name] = Path(sys.modules[f"cascade_hunters.{name}"].__file__)
    json_dump(args.output / "run.json", dict(command=sys.argv, revision=os.environ["STUDY_REVISION"],
              data=DATA_ID, atlas=str(args.atlas), script=digest(Path(__file__)), platform=platform.platform(),
              python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
              affinity=sorted(os.sched_getaffinity(0)), prefilter=PREFILTER, fine_step=FINE_STEP,
              seed=SEED if synthetic else None, modes=modes, inputs=inputs,
              source={name: digest(file) for name, file in provenance.items()}))
    reports = {}
    imported = {}
    for directory in args.compare:
        earlier = read_json(directory / "run.json")
        require(earlier["inputs"] == inputs and earlier["revision"] == os.environ["STUDY_REVISION"]
                and earlier["prefilter"] == PREFILTER and earlier["fine_step"] == FINE_STEP,
                f"Changed comparison inputs in {directory}")
        checksums = directory / "outputs.json"
        saved = read_json(checksums) if checksums.is_file() else None
        for mode in MODES:
            file = directory / f"{mode}.json"
            if file.is_file():
                require(mode not in reports, f"Duplicate comparison result for {mode}")
                sha = digest(file)
                if saved is not None:
                    require(sha == saved[file.name], f"Changed comparison result {file}")
                reports[mode] = read_json(file)
                imported[str(file)] = sha
    if imported:
        json_dump(args.output / "imported.json", imported)
    for mode in modes:
        print(mode, flush=True)
        start = perf_counter()
        level, treatment = MODES[mode]
        matcher._physical = PhysicalSearch(matcher)
        if mode == "archive_raw":
            cascades = dict(zip(matcher.names, matcher._physical.cascades, strict=True))
            for name, cascade in cascades.items():
                cascade.meta = {"name": name}
            coverage, neutrality = {"published_rows": N_PUBLISHED}, None
        else:
            matcher._physical.cascades.clear()
            cascades, coverage, neutrality = build_library(matcher.names, hashes, level, treatment, atlas)
            matcher._physical.cascades = list(cascades.values())
        prepare_seconds = perf_counter() - start
        run = score_library(matcher, dev, synthetic, cascades, labels)
        run.update(coverage=coverage, neutral_asymmetry=neutrality, prepare_seconds=prepare_seconds)
        report = run["probe"]["overall"]
        if mode == "archive_raw":
            require((report["exact"], report["near"], report["weighted_score"]) == (59, 60, 100),
                    "Archive replay differs")
        if mode == "archive_identity" and "archive_raw" in reports:
            reference = reports["archive_raw"]
            require(run["probe_scores"] == reference["probe_scores"]
                    and run["probe"]["cases"] == reference["probe"]["cases"],
                    "Identity path changed at least one score")
        json_dump(args.output / f"{mode}.json", run)
        reports[mode] = run
        del cascades
        matcher._physical = None
        print(f"{mode}: {report['exact']} exact, {report['near']} near, {report['weighted_score']:.3f}", flush=True)
    compare = {}
    for ref in ("archive_raw", "archive_matched", "eighth", "sixteenth", "hybrid", "half", "quarter", "reduced",
                "narrow"):
        if ref in reports:
            compare[ref] = {name: comparison(reports[ref]["probe"], current["probe"])
                            for name, current in reports.items() if name != ref}
    json_dump(args.output / "comparisons.json", compare)
    json_dump(args.output / "outputs.json", {p.name: digest(p) for p in sorted(args.output.glob("*.json"))})


if __name__ == "__main__":
    main()
