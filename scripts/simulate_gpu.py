"""Run one tbg-ipt point or a continuation sweep on CUDA or with adaptive CPU mixing."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external" / "tbg-ipt" / "src"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", type=int, default=0, help="ordinal within CUDA_VISIBLE_DEVICES")
    modes = parser.add_subparsers(dest="mode", required=True)
    point = modes.add_parser("point", allow_abbrev=False)
    point.add_argument("nu", type=float)
    point.add_argument("--out", type=Path, required=True)
    point.add_argument("--mix", type=float, help="fixed or random mixing, excludes --adaptive")
    sweep = modes.add_parser("sweep", allow_abbrev=False)
    sweep.add_argument("--dir", type=Path, required=True)
    sweep.add_argument("--seed-dir", type=Path, help="initialize each filling from a converged map at nearby parameters")
    sweep.add_argument("--start", type=float, default=0.)
    sweep.add_argument("--stop", type=float, default=3.8)
    sweep.add_argument("--step", type=float, default=.2)
    sweep.add_argument("--eta", type=float, default=.25)
    sweep.add_argument("--eta_s", type=float, default=0.)
    sweep.add_argument("--retries", type=int, default=2)
    sweep.add_argument("--maxit_try", type=int)
    sweep.add_argument("--fill", action="store_true",
                       help="retry unconverged points from the other side after the sweep")
    for mode in (point, sweep):
        backend = mode.add_mutually_exclusive_group()
        backend.add_argument("--guarded", action="store_true",
                             help="FP64 local filling bracket, strict tolerance and per-point RNG")
        if mode is sweep:
            backend.add_argument("--parallel", action="store_true", help="solve independent --seed-dir points on concurrent CUDA streams")
        backend.add_argument("--adaptive", choices=("cpu", "cuda"),
                             help="validated Aitken mixing with CPU or CUDA FP64 lattice")
        mode.add_argument("--amin", type=float)
        mode.add_argument("--amax", type=float)
        backend.add_argument("--accelerated", action="store_true", help="experimental Anderson acceleration with mixed precision")
        backend.add_argument("--mixed", action="store_true", help="FP32 intermediate lattice, FP64 IPT and final evaluation")
        backend.add_argument("--hybrid", action="store_true", help="previous FP64 GPU lattice with CPU iteration")
        mode.add_argument("--T", type=float, default=11.6)
        mode.add_argument("--sample_len", type=int, default=6)
        mode.add_argument("--wmax", type=float, default=300.)
        mode.add_argument("--dw", type=float, default=.25)
        mode.add_argument("--maxit", type=int)
        mode.add_argument("--seed", type=Path)
    a = parser.parse_args()
    if a.amin is None:
        a.amin = .03 if a.adaptive else .05
    if a.amax is None:
        a.amax = .15 if a.adaptive else .2
    if a.maxit is None:
        a.maxit = 200 if a.adaptive else (60 if a.mode == "point" else 80)
    if a.mode == "sweep" and a.maxit_try is None:
        a.maxit_try = a.maxit if a.adaptive else 100
    if a.guarded and (a.maxit > 1024 or (a.mode == "sweep" and a.eta_s)):
        parser.error("--guarded requires eta_s=0 and at most 1024 iterations")
    if any(isinstance(x, float) and not np.isfinite(x) for x in vars(a).values()):
        parser.error("expected finite numbers")
    if min(a.T, a.dw, a.wmax, a.sample_len, a.maxit) <= 0 or round(a.wmax/a.dw) < 1:
        parser.error("expected positive T, grid sizes and iteration limit with at least 3 frequencies")
    if not 0 < a.amin <= a.amax <= 1:
        parser.error("expected 0 < amin <= amax <= 1")
    if a.mode == "point":
        if a.adaptive and a.mix is not None:
            parser.error("--adaptive excludes --mix")
        if a.out.suffix != ".npz":
            parser.error("--out must be a new .npz file")
        if a.out.exists():
            parser.error(f"output already exists: {a.out}")
    else:
        if a.parallel and a.seed_dir is None:
            parser.error("--parallel requires --seed-dir")
        if a.parallel and (a.eta_s or a.maxit > 1024):
            parser.error("--parallel requires eta_s=0 and at most 1024 iterations")
        if a.seed_dir is not None and (a.seed or not a.seed_dir.is_dir()):
            parser.error("--seed-dir needs an existing directory and excludes --seed")
        if abs(a.step) < .01 or (a.stop-a.start)*a.step < 0:
            parser.error("step must lead towards stop and be at least 0.01 in magnitude")
        if any(x != round(x, 2) for x in (a.start, a.stop, a.step)):
            parser.error("upstream sweep filenames encode at most two decimal places")
        if a.retries < 0 or a.maxit_try < 1:
            parser.error("invalid retry settings")
        if a.dir.exists():
            parser.error(f"sweep requires a new directory: {a.dir}")
    return a


def valid(result, target):
    return (bool(result["converged"]) and abs(float(result["nu"]) - target) < 1e-4
            and all(np.isfinite(result[key]).all() for key in ("sig", "dm", "Gloc", "hist")))


def check(path, target):
    if not path.is_file():
        print(f"Missing result: {path}", file=sys.stderr)
        return False
    with np.load(path) as r:
        if valid(r, target):
            return True
    print(f"Unconverged or invalid result: {path}", file=sys.stderr)
    return False


# Continuation and mixing follow external/tbg-ipt/src/sweep.py (MIT,
# Copyright (c) 2026 Andrey Ustyuzhanin and the tbg-ipt contributors).
def solve_with_retries(solver, a, target, seed):
    best = None
    best_error = float("inf")
    adaptive = getattr(a, "adaptive", None)
    for attempt in range(a.retries + 1):
        # A deterministic retry needs different damping even at the same budget.
        power = attempt if adaptive else min(attempt, 1)
        mix = (.6**power * a.amin, .75**power * a.amax)
        options = {} if adaptive else dict(mix=-1, rng_seed=1000 + attempt if attempt else None)
        limit = a.maxit if attempt == a.retries else min(a.maxit_try, a.maxit)
        try:
            r = solver(float(target), a.T, a.sample_len, a.wmax, a.dw, seed=seed,
                       maxit=limit, verbose=False, eta=a.eta, amix=mix, eta_s=a.eta_s, **options)
        except (FloatingPointError, ValueError, ZeroDivisionError, SystemError) as exc:
            print(f"nu {target:+.2f} attempt {attempt} failed: {exc}", flush=True)
            continue
        r["attempt"] = attempt
        # A smaller dSig alone cannot outweigh failed density convergence.
        if valid(r, target):
            return r
        error = np.max([r["hist"][-1, 7] / 5e-3, r["hist"][-1, 8] / 5e-4,
                        abs(r["nu"] - target) / 1e-4])
        if not np.isfinite(error) or not np.isfinite(r["hist"]).all():
            error = float("inf")
        if best is None or error < best_error:
            best, best_error = r, error
    if best is None:
        raise RuntimeError(f"All attempts failed at nu {target:+.2f}")
    return best


def fill_missing(solver, a, paths, failed=None):
    """Retry from a converged outer neighbor as in tbg-ipt/src/fill.py."""
    step = abs(a.step)
    for target in sorted(paths if failed is None else failed, key=abs, reverse=True):
        path = paths[target]
        with np.load(path) as r:
            if valid(r, target):
                continue
        delta = -step if target < 0 else step
        outer, inner = round(target + delta, 2), round(target - delta, 2)
        if outer not in paths or not check(paths[outer], outer):
            continue
        seeds = [("right", paths[outer])]
        with np.load(paths[outer]) as right:
            ref = right["Gloc"][:, 8:].imag.sum(1)
            if inner in paths and check(paths[inner], inner):
                with np.load(paths[inner]) as left:
                    avg = {k: .5*(right[k] + left[k]) for k in ("dm", "sig", "mu", "dmk")
                           if k in right and k in left}
                avg_path = a.dir / "fill" / f"seed_avg_{target:+.2f}.npz"
                avg_path.parent.mkdir(exist_ok=True)
                np.savez(avg_path, w=right["w"], **avg)
                seeds.append(("avg", avg_path))
        choices = []
        for label, seed in seeds:
            if getattr(a, "adaptive", None):
                options = dict(amix=(a.amin, a.amax), maxit=a.maxit)
            else:
                options = dict(mix=-1, rng_seed=2000 + len(choices), amix=(.03, .15), maxit=150)
            try:
                r = solver(float(target), a.T, a.sample_len, a.wmax, a.dw, seed=seed,
                           verbose=False, eta=a.eta, eta_s=a.eta_s, **options)
            except (FloatingPointError, ValueError, ZeroDivisionError, SystemError) as exc:
                print(f"nu {target:+.2f} seed {label} failed: {exc}", flush=True)
                continue
            if valid(r, target):
                r["seed_from"] = label
                choices.append(r)
        if choices:
            choices.sort(key=lambda r: abs(r["Gloc"][:, 8:].imag.sum(1) - ref).max())
            (a.dir / "unconverged").mkdir(exist_ok=True)
            path.rename(a.dir / "unconverged" / path.name)
            np.savez(path, **choices[0])
            if len(choices) > 1:
                (a.dir / "alt").mkdir(exist_ok=True)
                np.savez(a.dir / "alt" / path.name, **choices[1])
            print(f"nu {target:+.2f} filled from {choices[0]['seed_from']}", flush=True)


def write_point(path, target, result):
    with path.open("xb") as stream:
        np.savez(stream, **result)
    return check(path, target)


def map_seed(directory, target):
    """Load only continuation data, leaving the input map untouched."""
    path = directory / f"nu_{target:+.2f}.npz"
    with np.load(path, allow_pickle=False) as data:
        if not bool(data["converged"]) or not abs(float(data["nu"]) - target) < 1e-4:
            raise ValueError(f"Invalid starting point for {target:+.2f}: {path}")
        return {key: data[key] for key in ("w", "dm", "sig", "mu")}


def forward(solver, a, paths, mixed, verbose=False):
    """Keep continuation serial with bounded, asynchronous checkpoint I/O."""
    failures = []
    save = write_point
    accelerated = getattr(a, "accelerated", False)
    if accelerated:
        if __package__:
            from .checkpoints import write_point as save
        else:
            from checkpoints import write_point as save
    seed = a.seed
    pending = deque()
    workers = 2 if accelerated else 1
    seed_dir = getattr(a, "seed_dir", None)
    with (ThreadPoolExecutor(max_workers=workers) if mixed else nullcontext()) as writer:
        # Each map seed is independent. Read at most one ahead on the
        # checkpoint thread while the GPU computes the current point.
        ahead = iter(paths)
        if seed_dir is not None and mixed and paths:
            prepared = writer.submit(map_seed, seed_dir, next(ahead))
        for target, path in paths.items():
            start = perf_counter()
            if seed_dir is not None and mixed:
                seed = prepared.result()
                following = next(ahead, None)
                if following is not None:
                    prepared = writer.submit(map_seed, seed_dir, following)
            elif seed_dir is not None:
                seed = seed_dir / path.name
                if not check(seed, target):
                    raise ValueError(f"Invalid starting point: {seed}")
            result = solve_with_retries(solver, a, target, seed)
            if writer is None:
                if not write_point(path, target, result):
                    failures.append(target)
                else:
                    seed = path
            else:
                # Results own their arrays. Drain in order before filling gaps.
                if len(pending) == workers:
                    previous, job = pending.popleft()
                    if not job.result():
                        failures.append(previous)
                pending.append((target, writer.submit(save, path, target, result)))
                if valid(result, target):
                    seed = result
            if verbose:
                status = "converged" if valid(result, target) else "FAILED"
                print(f"nu {target:+.2f} | {status} | "
                      f"{len(result['hist'])} iterations | attempt {result['attempt']} | "
                      f"{perf_counter()-start:.2f} s", flush=True)
        for previous, job in pending:
            if not job.result():
                failures.append(previous)
    return failures


def select_solver(a):
    if a.adaptive == "cpu":
        from ipt_adaptive import solve
        print("CPU | adaptive FP64", flush=True)
        return solve

    import cupy as cp
    from ipt_gpu import solve_accelerated, solve_gpu, solve_hybrid, solve_resident

    if not 0 <= a.device < cp.cuda.runtime.getDeviceCount():
        sys.exit(f"No visible CUDA device {a.device}")
    cp.cuda.Device(a.device).use()
    name = cp.cuda.runtime.getDeviceProperties(a.device)["name"].decode()
    solver = partial(solve_resident, mixed=True) if a.mixed else solve_hybrid if a.hybrid else solve_gpu
    precision = "mixed FP32/FP64" if a.mixed else "hybrid FP64" if a.hybrid else "FP64"
    if a.adaptive == "cuda":
        from ipt_adaptive import solve
        from ipt_gpu import GpuLattice
        solver, precision = partial(solve, lattice=GpuLattice), "adaptive FP64 (host iteration)"
    elif a.guarded:
        solver = partial(solve_resident, guarded=True)
        precision = "guarded FP64"
    if a.mode == "sweep" and a.parallel:
        solver, precision = solve_accelerated, "parallel Anderson FP32/FP64"
    if a.accelerated:
        solver, precision = solve_accelerated, "experimental Anderson FP32/FP64"
        if a.mode == "sweep" and a.seed_dir is None:
            print("Warning: accelerated continuation can change spectral branches. "
                  "Compare with --mixed before using the results.", file=sys.stderr)
    print(f"CUDA {a.device} | {name} | {precision}", flush=True)
    return solver


def main():
    a = parse_args()
    sys.path[:0] = [str(ROOT / "src"), str(UPSTREAM)]
    solver = select_solver(a)
    if a.mode == "point":
        options = {} if a.adaptive else dict(mix=-1. if a.mix is None else a.mix)
        result = solver(a.nu, a.T, a.sample_len, a.wmax, a.dw, amix=(a.amin, a.amax),
                        maxit=a.maxit, seed=a.seed, **options)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("xb") as stream:
            np.savez(stream, **result)
        print(f"Saved {a.out}")
        return 0 if check(a.out, a.nu) else 1

    nu = np.round(np.arange(a.start, a.stop + 1e-9*np.sign(a.step), a.step), 3)
    expected = [a.dir / f"nu_{n:+.2f}.npz" for n in nu]
    if not expected or len(set(expected)) != len(expected):
        sys.exit("Empty sweep or duplicate filenames at upstream precision")
    a.dir.mkdir(parents=True, exist_ok=False)
    paths = dict(zip(nu, expected))
    if a.parallel:
        if __package__:
            from .parallel_sweep import parallel_forward
        else:
            from parallel_sweep import parallel_forward
        failures = parallel_forward(a, paths, verbose=True)["failed_points"]
    else:
        failures = forward(solver, a, paths, a.mixed or a.accelerated, verbose=True)
    if failures and a.fill:
        fill_missing(solver, a, paths, failures)
        failures = [n for n in failures if not check(paths[n], n)]
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
