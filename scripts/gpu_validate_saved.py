"""Recheck the control map and saved solver outputs on their native grids."""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import os

import numpy as np

if __package__:
    from .download_data import DATA
else:
    from download_data import DATA


ROOT = Path(__file__).resolve().parents[1]
MAP = "theory/ipt/th1.06_xi10_eps6.npz"
FILLING_ATOL = 1e-4
FOCUS = (0.9, 1.8)
MAPS = {
    "cpu_saved": "outputs/perf40/cpu-grid-01",
    "gpu_fp64_saved": "outputs/perf40/full",
    "gpu_mixed_saved": "outputs/perf5/cli",
    "gpu_mixed_scan": "outputs/next/scan/resident_01",
    "gpu_accelerated_scan": "outputs/next/scan/accelerated_01",
    "gpu_accelerated_streams": "outputs/streams/final/accelerated_01",
    "gpu_parallel_streams": "outputs/streams/final/parallel_01",
}
PAIRS = {
    "gpu_fp64_saved": "cpu_saved",
    "gpu_mixed_saved": "gpu_fp64_saved",
    "gpu_mixed_scan": "gpu_mixed_saved",
    "gpu_accelerated_scan": "gpu_mixed_scan",
    "gpu_accelerated_streams": "gpu_accelerated_scan",
    "gpu_parallel_streams": "gpu_accelerated_streams",
}
BRANCH_FILES = {
    "gpu_fp64_alternative": "outputs/perf40/full/alt/nu_+1.80.npz",
    "gpu_fp64_initial_failed": "outputs/perf40/full/unconverged/nu_+1.80.npz",
    "gpu_mixed_initial_failed": "outputs/perf5/cli/unconverged/nu_+1.80.npz",
    "initial_map_11_7": "outputs/next/initial117/nu_+1.80.npz",
    "initial_map_11_7_failed": "outputs/next/initial117/unconverged/nu_+1.80.npz",
    "cli_mixed0_seed2002": "outputs/perf5/branches/cli-mixed0-seed2002.npz",
    "cli_mixed1_seed2002": "outputs/perf5/branches/cli-mixed1-seed2002.npz",
    "full_mixed0_seed2001": "outputs/perf5/branches/full-mixed0-seed2001.npz",
    "full_mixed0_seed2002": "outputs/perf5/branches/full-mixed0-seed2002.npz",
    "full_mixed1_seed2002": "outputs/perf5/branches/full-mixed1-seed2002.npz",
}
BRANCH_PAIRS = {
    "full_mixed0_seed2001": "full_mixed0_seed2002",
    "full_mixed1_seed2002": "full_mixed0_seed2002",
    "cli_mixed1_seed2002": "cli_mixed0_seed2002",
    "gpu_parallel_streams": "initial_map_11_7",
    "gpu_mixed_saved": "gpu_mixed_initial_failed",
    "gpu_fp64_saved": "gpu_fp64_alternative",
}


@dataclass
class Point:
    path: str
    w: np.ndarray
    nu: float
    A_f: np.ndarray
    A_c: np.ndarray
    sigma: np.ndarray
    mu: float
    nf: float
    T: float
    params: dict
    solver_settings: dict
    converged: bool | None = None
    iterations: int | None = None
    r_sig: float | None = None
    r_dm: float | None = None
    attempt: int | None = None
    seed_from: str | None = None


def finite_scalar(values, key):
    value = float(values[key])
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite {key}: {value}")
    return value


def reference_map(path, label):
    with np.load(path, allow_pickle=False) as data:
        nu = data["nu"]
        w = data["w"]
        if nu.ndim != 1 or not np.isfinite(nu).all() or not np.all(np.diff(nu) > 0):
            raise ValueError(f"Invalid filling grid in {path}")
        if w.ndim != 1 or not np.isfinite(w).all() or not np.all(np.diff(w) > 0):
            raise ValueError(f"Invalid frequency grid in {path}")
        nominal = np.round(nu, 2)
        if len(set(nominal)) != len(nu) or np.any(np.abs(nominal - nu) >= FILLING_ATOL):
            raise ValueError(f"Expected unique nominal centesimal nodes within {FILLING_ATOL} of published fillings")
        spectra = [np.asarray(data[k], dtype=dtype) for k, dtype in
                   (("A_f", np.float64), ("A_c", np.float64), ("sigma", np.complex128))]
        if any(a.shape != (len(nu), len(w)) or not np.isfinite(a).all() for a in spectra):
            raise ValueError(f"Invalid published spectral array in {path}")
        params = json.loads(str(data["params_json"]))
        settings = {"solver": str(data["solver"])}
        points = {}
        temperature = finite_scalar(data, "T_K")
        for i, target in enumerate(nominal):
            point = Point(label, w, float(nu[i]), *(a[i] for a in spectra),
                          float(data["mu"][i]), float(data["n_f"][i]), temperature, params, settings)
            if not np.isfinite([point.mu, point.nf]).all():
                raise ValueError(f"Invalid reference μ or n_f at filling {target}")
            points[float(target) or 0.] = point
        return points


def saved_point(path, label):
    with np.load(path, allow_pickle=False) as data:
        gloc, w, sigma, history = (data[k] for k in ("Gloc", "w", "sig", "hist"))
        if (w.ndim != 1 or gloc.shape != (len(w), 12) or sigma.shape != w.shape
                or history.ndim != 2 or not len(history) or history.shape[1] < 10):
            raise ValueError(f"Invalid saved point shape in {path}")
        if not all(np.isfinite(a).all() for a in (w, gloc, sigma, history)):
            raise ValueError(f"Nonfinite saved point in {path}")
        # The four f orbitals follow the eight itinerant orbitals in Gloc.
        A_f = -gloc[:, 8:].imag.sum(axis=1) / np.pi
        A_c = -gloc[:, :8].imag.sum(axis=1) / np.pi
        settings = {key: finite_scalar(data, key) for key in
                    ("eta", "eta_s", "sample_len", "gamma_c", "U", "U2", "theta", "W1", "W3", "V", "J")}
        settings.update(terms=sorted(data["terms"].tolist()), amix=data["amix"].tolist())
        return Point(label, w, finite_scalar(data, "nu"), A_f, A_c, sigma,
                     finite_scalar(data, "mu"), finite_scalar(data, "nf"), finite_scalar(data, "T"),
                     json.loads(str(data["params_json"])), settings, bool(data["converged"]),
                     len(history), float(history[-1, 7]), float(history[-1, 8]),
                     int(data["attempt"]) if "attempt" in data else None,
                     str(data["seed_from"]) if "seed_from" in data else None)


def norm_squares(reference, candidate):
    residual = (candidate - reference).ravel()
    reference = reference.ravel()
    return float(np.vdot(residual, residual).real), float(np.vdot(reference, reference).real)


def relative_l2(error_sq, reference_sq):
    if reference_sq == 0:
        return 0. if error_sq == 0 else None
    return float(np.sqrt(error_sq / reference_sq))


def point_row(target, baseline, candidate, ref, got, comparison):
    if not np.array_equal(ref.w, got.w):
        raise ValueError(f"Frequency grids differ between {ref.path} and {got.path}")
    row = {
        "comparison": comparison,
        "baseline": baseline, "candidate": candidate, "nu_target": target,
        "source": got.path, "baseline_source": ref.path, "nu_ref": ref.nu, "nu_got": got.nu,
        "delta_nu": got.nu - ref.nu, "within_target_tol": abs(got.nu - target) < FILLING_ATOL,
        "T_ref": ref.T, "T_got": got.T, "same_T": got.T == ref.T,
        "same_thf_params": got.params["thf"] == ref.params["thf"],
        "mu_ref": ref.mu, "mu_got": got.mu, "delta_mu_meV": got.mu - ref.mu,
        "n_f_ref": ref.nf, "n_f_got": got.nf, "delta_n_f": got.nf - ref.nf,
        "converged": got.converged, "baseline_converged": ref.converged,
        "iterations": got.iterations, "final_dSig": got.r_sig, "final_dDM": got.r_dm,
        "attempt": got.attempt, "seed_from": got.seed_from,
    }
    for key in ("A_f", "A_c", "sigma"):
        ref_values, got_values = getattr(ref, key), getattr(got, key)
        error_sq, reference_sq = norm_squares(ref_values, got_values)
        abs_delta = np.abs(ref_values - got_values)
        worst_w = int(np.argmax(abs_delta))
        row[f"{key}_rel_l2"] = relative_l2(error_sq, reference_sq)
        row[f"{key}_max_abs"] = float(abs_delta[worst_w])
        row[f"{key}_max_abs_at_w_meV"] = float(ref.w[worst_w]) if abs_delta[worst_w] else None
        row[f"{key}_error_sq"] = error_sq
        row[f"{key}_reference_sq"] = reference_sq
    return row


def aggregate(rows):
    summary = {
        "points": len(rows),
        "converged_and_within_target_tol": sum(r["converged"] and r["within_target_tol"] for r in rows),
        "same_thf_params": all(r["same_thf_params"] for r in rows),
        "same_T": all(r["same_T"] for r in rows),
        "exact_saved_spectra": all(r["A_f_error_sq"] == 0 and r["A_c_error_sq"] == 0 for r in rows),
    }
    for key in ("A_f", "A_c", "sigma"):
        errors = sum(r[f"{key}_error_sq"] for r in rows)
        weights = sum(r[f"{key}_reference_sq"] for r in rows)
        summary[f"{key}_rel_l2"] = relative_l2(errors, weights)
        worst = max(rows, key=lambda r: (r[f"{key}_rel_l2"] is None, r[f"{key}_rel_l2"] or 0.))
        summary[f"{key}_worst_point"] = {"nu_target": worst["nu_target"], "rel_l2": worst[f"{key}_rel_l2"]}
    for key in ("delta_nu", "delta_mu_meV", "delta_n_f"):
        summary[f"max_abs_{key}"] = max(abs(r[key]) for r in rows)
    return summary


def relpath(path, root):
    path = path.resolve()
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def direct_report_check(root):
    path = root / "outputs/next/direct/report.json"
    report = json.loads(path.read_text())
    baseline, candidate = report["baseline"], report["candidate"]
    rows = report["relative_l2"]
    settings = report["settings"]
    all_raw_dirs = [path.parent / r[mode] for r in rows for mode in (baseline, candidate)]
    comparisons = []
    for row in rows:
        detail = {
            "baseline_dir": row[baseline], "candidate_dir": row[candidate],
            "recorded_map_rel_l2": row["overall"],
            "recorded_focus_rel_l2": [p for p in row["points"] if p["nu"] in FOCUS],
            "recorded_worst_points_A_f": sorted(row["points"], key=lambda p: p["A_f"] or 0., reverse=True)[:5],
        }
        both_dirs_exist = all((path.parent / row[k]).is_dir() for k in (baseline, candidate))
        if both_dirs_exist:
            raw_rows = []
            for point in row["points"]:
                target = point["nu"]
                filename = f"nu_{target:+.2f}.npz"
                ref_path = path.parent / row[baseline] / filename
                got_path = path.parent / row[candidate] / filename
                if not ref_path.is_file() or not got_path.is_file():
                    break
                ref = saved_point(ref_path, relpath(ref_path, root))
                got = saved_point(got_path, relpath(got_path, root))
                raw_rows.append(point_row(target, baseline, candidate, ref, got, "raw_direct_gpu_pair"))
            if len(raw_rows) == len(row["points"]):
                raw_map = aggregate(raw_rows)
                detail["recalculated_map"] = raw_map
                detail["matches_report"] = all(
                    np.isclose(raw_map[f"{key}_rel_l2"], row["overall"][key], rtol=1e-12, atol=0)
                    and all(np.isclose(raw[f"{key}_rel_l2"], old[key], rtol=1e-12, atol=0)
                            for raw, old in zip(raw_rows, row["points"], strict=True))
                    for key in ("A_f", "A_c")
                )
        comparisons.append(detail)

    return {
        "report": relpath(path, root),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "settings": settings, "device": report["device"], "all_converged": report["all_converged"],
        "spectra_valid": report["spectra_valid"],
        "raw_directories_present": sum(d.is_dir() for d in all_raw_dirs),
        "raw_directories_expected": len(all_raw_dirs),
        "raw_comparisons_performed": sum("matches_report" in r for r in comparisons),
        "comparisons": comparisons,
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        fields = [key for key in rows[0] if not key.endswith(("_error_sq", "_reference_sq"))]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def audit(root, reference_file, output):
    reference = reference_map(reference_file, relpath(reference_file, root))
    maps = {}
    for name, directory in MAPS.items():
        paths = {target: root / directory / f"nu_{target:+.2f}.npz" for target in reference}
        maps[name] = {target: saved_point(path, relpath(path, root)) for target, path in paths.items()}

    summaries, rows = {}, []
    for name, sweep in maps.items():
        map_rows = [point_row(target, "published", name, reference[target], point, "vs_published")
                    for target, point in sweep.items()]
        matching = aggregate(map_rows)
        if not matching["same_T"] or not matching["same_thf_params"]:
            raise ValueError(f"Saved map {name} does not match publication parameters or temperature")
        rows.extend(map_rows)
        settings = {json.dumps(point.solver_settings, sort_keys=True) for point in sweep.values()}
        summaries[name] = {
            "saved_directory": MAPS[name],
            "all": matching,
            "without_nu_1_8": aggregate([r for r in map_rows if r["nu_target"] != 1.8]),
            "solver_settings": [json.loads(s) for s in sorted(settings)],
        }

    pair_summaries = []
    for name, baseline in PAIRS.items():
        pair_rows = [point_row(target, baseline, name, maps[baseline][target], point, "saved_pair")
                     for target, point in maps[name].items()]
        rows.extend(pair_rows)
        pair_summaries.append({"baseline": baseline, "candidate": name, "all": aggregate(pair_rows),
                               "without_nu_1_8": aggregate([r for r in pair_rows if r["nu_target"] != 1.8])})

    focus_rows = [r for r in rows if r["nu_target"] in FOCUS]
    selected = {name: sweep[1.8] for name, sweep in maps.items()}
    for name, relative in BRANCH_FILES.items():
        point = saved_point(root / relative, relative)
        selected[name] = point
        relation = "saved_branch_vs_published" if point.T == reference[1.8].T else "different_T_diagnostic"
        focus_rows.append(point_row(1.8, "published", name, reference[1.8], point, relation))
    for name, baseline in BRANCH_PAIRS.items():
        pair = "saved_branch_pair" if selected[name].T == selected[baseline].T else "different_T_diagnostic"
        focus_rows.append(point_row(1.8, baseline, name, selected[baseline], selected[name], pair))

    first = next(iter(reference.values()))
    report = {
        "published": {
            "path": first.path, "sha256": hashlib.sha256(reference_file.read_bytes()).hexdigest(),
            "temperature_K": first.T, "points": len(reference), "frequency_count": len(first.w),
            "thf": first.params["thf"], "solver": first.solver_settings["solver"],
            "max_abs_achieved_minus_nominal_filling": max(abs(r.nu - nu) for nu, r in reference.items()),
        },
        "method": {
            "match": "Map saved filenames to nominal rounded published fillings; require identical frequency grids.",
            "l2": "Euclidean residual norm divided by the reference norm across all listed samples.",
            "filling_atol": FILLING_ATOL,
            "cross_temperature": "Different temperatures appear only as diagnostics in focus_points.csv.",
            "provenance": "Identifiers come from saved run directories, metadata and branch filenames. "
                          "The exact initialization arrays and RNG states are not embedded in branch archives.",
        },
        "saved_maps_vs_published": summaries,
        "saved_map_pairs": pair_summaries,
        "saved_focused_settings": {name: point.solver_settings for name, point in selected.items()},
        "direct_report_check": direct_report_check(root),
    }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_point.csv", rows)
    write_csv(output / "focus_points.csv", sorted(focus_rows, key=lambda r: r["nu_target"]))
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path,
                        default=Path(os.getenv("CASCADE_HUNTERS_DATA", DATA)) / MAP)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/gpu_validation/saved")
    args = parser.parse_args(argv)
    return audit(ROOT, args.reference, args.output)


if __name__ == "__main__":
    main()
