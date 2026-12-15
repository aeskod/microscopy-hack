"""Benchmark warmed GPU continuation sweeps on one device."""
import argparse
from contextlib import redirect_stdout
from functools import partial
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

if __package__:
    from .simulate_gpu import ROOT, UPSTREAM, check, fill_missing, forward
else:
    from simulate_gpu import ROOT, UPSTREAM, check, fill_missing, forward


SETTINGS = dict(T=11.6, sample_len=6, wmax=300., dw=.25, eta=.25, eta_s=0.,
                amin=.05, amax=.2, retries=2, maxit=200, maxit_try=100,
                seed=None, start=0., stop=3.8, step=.1)
TARGETS = tuple(i / 10 for i in range(39))


def point_path(directory, nu):
    return directory / f"nu_{nu:+.2f}.npz"


def run_sweep(solver, directory, mixed, accelerated=False, *, settings=None, seed_dir=None,
              device=0, parallel_forward=None):
    start = perf_counter()
    a = argparse.Namespace(dir=directory, accelerated=accelerated, seed_dir=seed_dir, device=device,
                           **(settings or SETTINGS))
    directory.mkdir()
    solver_seconds = 0.
    iterations = solver_calls = failed_solver_calls = 0

    def timed_solver(*args, **kwargs):
        nonlocal solver_seconds, iterations, solver_calls, failed_solver_calls
        solver_calls += 1
        started = perf_counter()
        try:
            result = solver(*args, **kwargs)
        except Exception:
            failed_solver_calls += 1
            raise
        finally:
            solver_seconds += perf_counter() - started
        iterations += len(result["hist"])
        return result

    paths = {nu: point_path(directory, nu) for nu in TARGETS}
    error = None
    extra = {}
    try:
        if parallel_forward is None:
            failed = forward(timed_solver, a, paths, mixed)
        else:
            metrics = parallel_forward(a, paths, verbose=False)
            extra = {k: metrics[k] for k in ("writer", "initial_mix") if k in metrics}
            failed = metrics["failed_points"]
            iterations = metrics["iterations"]
            solver_calls = metrics["solver_calls"]
            failed_solver_calls = metrics["failed_solver_calls"]
            solver_seconds = metrics["solver_seconds"]
    except RuntimeError as exc:
        error = str(exc)
        failed = [nu for nu, path in paths.items() if not path.is_file() or not check(path, nu)]
    if failed and error is None:
        fill_missing(timed_solver, a, paths, [nu for nu in failed if paths[nu].is_file()])
        failed = [nu for nu in failed if not check(paths[nu], nu)]

    return dict(directory=directory.name, seconds=perf_counter() - start,
                solver_seconds=solver_seconds, iterations=iterations, solver_calls=solver_calls,
                failed_solver_calls=failed_solver_calls, failed_points=failed, error=error, **extra)


def spectrum(result):
    local = result["Gloc"].imag
    return -np.stack((local[:, 8:].sum(1), local[:, :8].sum(1))) / np.pi


def relative_l2(reference, result):
    baseline = np.linalg.norm(reference)
    difference = np.linalg.norm(result - reference)
    if not np.isfinite(baseline) or not np.isfinite(difference):
        return None
    return float(difference / baseline) if baseline else (0. if not difference else None)


def compare_sweeps(root, baseline, candidate, baseline_name="hybrid", candidate_name="resident"):
    failed = set(baseline["failed_points"]) | set(candidate["failed_points"])
    reference_map, result_map, points = [], [], []
    for nu in TARGETS:
        if nu in failed:
            points.append(dict(nu=nu, A_f=None, A_c=None))
            continue
        with (np.load(point_path(root / baseline["directory"], nu)) as reference,
              np.load(point_path(root / candidate["directory"], nu)) as result):
            np.testing.assert_array_equal(result["w"], reference["w"], err_msg=f"nu={nu} frequency grid")
            ref, got = spectrum(reference), spectrum(result)
        if ref.shape != got.shape:
            raise ValueError(f"nu={nu} spectrum shape differs: {ref.shape} vs {got.shape}")
        points.append(dict(nu=nu, A_f=relative_l2(ref[0], got[0]), A_c=relative_l2(ref[1], got[1])))
        reference_map.append(ref)
        result_map.append(got)

    overall = dict(A_f=None, A_c=None)
    if not failed:
        ref, got = np.stack(reference_map, axis=1), np.stack(result_map, axis=1)
        overall = dict(A_f=relative_l2(ref[0], got[0]), A_c=relative_l2(ref[1], got[1]))
    return {baseline_name: baseline["directory"], candidate_name: candidate["directory"],
            "points": points, "overall": overall}


def spectrum_failures(comparisons, candidate, max_relative_l2, max_point_relative_l2):
    failures = []
    for comparison in comparisons:
        run = comparison[candidate]
        for row in [comparison["overall"], *comparison["points"]]:
            point = row.get("nu")
            location = "whole sweep" if point is None else f"nu={point:+.2f}"
            limit = max_relative_l2 if point is None else max_point_relative_l2
            for field in ("A_f", "A_c"):
                value = row[field]
                if value is None or not np.isfinite(value):
                    failures.append(f"{run}, {location}: unavailable relative L2 for {field}")
                elif limit is not None and value > limit:
                    failures.append(f"{run}, {location}: {field} relative L2 {value:.6g} exceeds {limit:g}")
    return failures


def compare_reference(directory, temperature, root, runs, candidate, map_limit, point_limit):
    """Check the independent reference outside the measured sweep."""
    failed = []
    messages = []
    directory = directory.resolve()
    for nu in TARGETS:
        path = point_path(directory, nu)
        try:
            if not check(path, nu):
                raise ValueError("missing, invalid, or unconverged")
            with np.load(path, allow_pickle=False) as result:
                if not np.isclose(float(result["T"]), temperature, atol=1e-9, rtol=0.):
                    raise ValueError(f"expected T={temperature:g} K")
        except (OSError, BadZipFile, KeyError, ValueError) as exc:
            failed.append(nu)
            messages.append(f"Reference {path.name} at {directory} is unusable: {exc}")
    reference = dict(directory=str(directory), failed_points=failed)
    comparisons = []
    for run in runs:
        try:
            comparisons.append(compare_sweeps(root, reference, run, "reference", candidate))
        except (AssertionError, OSError, BadZipFile, KeyError, ValueError) as exc:
            messages.append(f"Reference comparison for {run['directory']} failed: {exc}")
    if not messages and all(not run["failed_points"] and run["error"] is None for run in runs):
        messages.extend(f"Reference comparison for {failure}" for failure in
                        spectrum_failures(comparisons, candidate, map_limit, point_limit))
    return comparisons, messages


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", type=int, default=0, help="ordinal within CUDA_VISIBLE_DEVICES")
    parser.add_argument("--T", type=float, default=SETTINGS["T"])
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed-dir", type=Path, help="give both solvers the same existing map")
    seeds.add_argument("--candidate-seed-dir", type=Path,
                        help="use an existing initial map only for the accelerated solver (includes read time)")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--min-speedup", type=float, help="require this median end-to-end speedup")
    parser.add_argument("--max-relative-l2", type=float,
                        help="maximum relative L2 for each full spectrum map (default 0.01 with --accelerated or --parallel)")
    parser.add_argument("--max-point-relative-l2", type=float,
                        help="maximum relative L2 at each filling (default 0.05 with --accelerated or --parallel)")
    parser.add_argument("--reference-dir", type=Path,
                        help="check --parallel against an independent converged map at the target temperature")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fp64", action="store_true", help="use FP64 throughout the resident solver")
    mode.add_argument("--accelerated", action="store_true",
                      help="compare the accelerated solver against the mixed resident solver")
    mode.add_argument("--parallel", action="store_true",
                      help="compare the parallel and accelerated solvers with the same initial map")
    args = parser.parse_args(argv)
    if args.accelerated or args.parallel:
        if args.max_relative_l2 is None:
            args.max_relative_l2 = .01
        if args.max_point_relative_l2 is None:
            args.max_point_relative_l2 = .05
    if not np.isfinite(args.T) or args.T <= 0:
        parser.error("--T must be positive and finite")
    if args.candidate_seed_dir is not None and (not args.accelerated or not args.candidate_seed_dir.is_dir()):
        parser.error("--candidate-seed-dir requires --accelerated and an existing directory")
    if args.seed_dir is not None and not args.seed_dir.is_dir():
        parser.error("--seed-dir requires an existing directory")
    if args.parallel and args.seed_dir is None:
        parser.error("--parallel requires --seed-dir")
    if args.reference_dir is not None and (not args.parallel or not args.reference_dir.is_dir()):
        parser.error("--reference-dir requires --parallel and an existing directory")
    settings = SETTINGS | dict(T=args.T)
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.min_speedup is not None and (not np.isfinite(args.min_speedup) or args.min_speedup <= 0):
        parser.error("--min-speedup must be positive and finite")
    for name in ("max_relative_l2", "max_point_relative_l2"):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value < 0):
            parser.error(f"--{name.replace('_', '-')} must be nonnegative and finite")
    if args.output_root.exists():
        parser.error(f"output already exists: {args.output_root}")

    sys.path[:0] = [str(ROOT / "src"), str(UPSTREAM)]
    import cupy as cp
    import dmft_ipt
    from ipt_gpu import solve_resident

    mixed = not args.fp64
    resident = partial(solve_resident, mixed=mixed)
    if args.parallel:
        from ipt_gpu import solve_accelerated
        if __package__:
            from .parallel_sweep import parallel_forward, warm_parallel
        else:
            from parallel_sweep import parallel_forward, warm_parallel
        cases = (("accelerated", solve_accelerated, True), ("parallel", solve_accelerated, True))
    elif args.accelerated:
        from ipt_gpu import solve_accelerated
        cases = (("resident", resident, True), ("accelerated", solve_accelerated, True))
    else:
        from ipt_gpu import solve_hybrid
        cases = (("hybrid", solve_hybrid, False), ("resident", resident, mixed))

    if not 0 <= args.device < cp.cuda.runtime.getDeviceCount():
        parser.error(f"no visible CUDA device {args.device}")
    cp.cuda.Device(args.device).use()
    device = cp.cuda.runtime.getDeviceProperties(args.device)["name"].decode()
    try:
        args.output_root.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"output already exists: {args.output_root}")

    baseline, candidate = [name for name, _, _ in cases]
    runs = {name: [] for name, _, _ in cases}
    a = argparse.Namespace(**settings, seed_dir=args.seed_dir, device=args.device)
    with redirect_stdout(sys.stderr):
        for name, solver, buffered in cases:
            if name == "parallel":
                warm_parallel(a)
            else:
                solver(a.start, a.T, a.sample_len, a.wmax, a.dw, seed=a.seed, maxit=1,
                       verbose=False, mix=-1, eta=a.eta, amix=(a.amin, a.amax), eta_s=a.eta_s, rng_seed=1)
            for i in range(1, args.repeat + 1):
                # Preserve the object referenced by the hybrid solver's bound globals.
                dmft_ipt.rng.bit_generator.state = np.random.default_rng(1).bit_generator.state
                run = run_sweep(
                    solver, args.output_root / f"{name}_{i:02d}", buffered, name in {"accelerated", "parallel"},
                    settings=settings, device=args.device,
                    seed_dir=args.seed_dir or (args.candidate_seed_dir if name == candidate else None),
                    parallel_forward=parallel_forward if name == "parallel" else None,
                )
                runs[name].append(run)
                print(f"{run['directory']}: {run['seconds']:.3f} s, {len(run['failed_points'])} failed points",
                      flush=True)

    times = {name: median(run["seconds"] for run in group) for name, group in runs.items()}
    solver_times = {name: median(run["solver_seconds"] for run in group) for name, group in runs.items()}
    speedup = times[baseline] / times[candidate]
    converged = all(not run["failed_points"] and run["error"] is None for group in runs.values() for run in group)
    comparisons = [compare_sweeps(args.output_root, reference, result, baseline, candidate)
                   for reference, result in zip(runs[baseline], runs[candidate], strict=True)]
    failures = spectrum_failures(comparisons, candidate, args.max_relative_l2,
                                 args.max_point_relative_l2) if converged else []
    reference_comparisons = None
    if args.reference_dir is not None:
        reference_comparisons, reference_failures = compare_reference(
            args.reference_dir, args.T, args.output_root, runs[candidate], candidate,
            args.max_relative_l2, args.max_point_relative_l2,
        )
        failures.extend(reference_failures)
    report = dict(device=device, device_ordinal=args.device, cupy=cp.__version__,
                  baseline=baseline, candidate=candidate,
                  settings=settings | dict(seed_dir=str(args.seed_dir) if args.seed_dir else None,
                                           candidate_seed_dir=str(args.candidate_seed_dir) if args.candidate_seed_dir else None,
                                           mixed=mixed, repeat=args.repeat, min_speedup=args.min_speedup,
                                           max_relative_l2=args.max_relative_l2,
                                           max_point_relative_l2=args.max_point_relative_l2,
                                           IPT_TERMS=os.getenv("IPT_TERMS", ""), IPT_PARAMS=os.getenv("IPT_PARAMS", "")),
                  runs=runs, median_seconds=times, median_solver_seconds=solver_times,
                  speedup=speedup, all_converged=converged, relative_l2=comparisons,
                  spectra_valid=converged and not failures, spectrum_failures=failures)
    if reference_comparisons is not None:
        report["settings"]["reference_dir"] = str(args.reference_dir)
        report["reference_relative_l2"] = reference_comparisons
    data = json.dumps(report, indent=2, allow_nan=False)
    (args.output_root / "report.json").write_text(data + "\n", encoding="utf-8")
    print(data)
    if not converged:
        print("One or more sweeps did not converge at all 39 points", file=sys.stderr)
        return 1
    if failures:
        print(f"Spectral comparison failed ({len(failures)} discrepancies). {failures[0]}", file=sys.stderr)
        return 1
    if args.min_speedup is not None and speedup < args.min_speedup:
        print(f"Median speedup {speedup:.2f}x below target {args.min_speedup:g}x", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
