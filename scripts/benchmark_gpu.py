"""Time and validate warm, complete GPU solves against CPU or hybrid GPU."""
import argparse
import json
from functools import partial
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np
import numba

ROOT = Path(__file__).resolve().parents[1]


def compare(result, reference, errors):
    if result.keys() != reference.keys():
        raise AssertionError(f"Result fields differ: {sorted(result.keys() ^ reference.keys())}")
    for field, value in reference.items():
        ref, got = np.asarray(value), np.asarray(result[field])
        if got.shape != ref.shape:
            raise AssertionError(f"{field} shape differs: {got.shape} vs {ref.shape}")
        if np.issubdtype(ref.dtype, np.number):
            if not np.isfinite(got).all():
                raise AssertionError(f"{field} contains non-finite values")
            np.testing.assert_allclose(got, ref, rtol=1e-9, atol=2e-9, equal_nan=False, err_msg=field)
            errors[field] = max(errors.get(field, 0.), float(np.max(np.abs(got - ref), initial=0)))
        else:
            np.testing.assert_array_equal(got, ref, err_msg=field)


def compare_mixed(result, reference, errors):
    """Require matching work and bound deviations of the final physical outputs."""
    if result.keys() != reference.keys() or len(result["hist"]) != len(reference["hist"]):
        raise AssertionError("Mixed precision changed fields or iteration count")
    for field, value in reference.items():
        ref, got = np.asarray(value), np.asarray(result[field])
        if not np.issubdtype(ref.dtype, np.number):
            np.testing.assert_array_equal(got, ref, err_msg=field)
            continue
        if ref.shape != got.shape or not (np.isfinite(got).all() and np.isfinite(ref).all()):
            raise AssertionError(f"Invalid {field}")
        errors[field] = max(errors.get(field, 0.), float(np.max(np.abs(got - ref), initial=0)))
    for field in ("Gloc", "sig"):
        ref = reference[field]
        rel = float(np.linalg.norm(result[field] - ref) / max(np.linalg.norm(ref), 1e-15))
        errors[field + "_relative_l2"] = max(errors.get(field + "_relative_l2", 0.), rel)
        if rel > 1e-3:
            raise AssertionError(f"Mixed precision {field} relative error {rel:g} exceeds 0.001")
    if errors["dm"] > 5e-4 or errors["mu"] > .01:
        raise AssertionError("Mixed precision changed density or chemical potential beyond benchmark bounds")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--baseline", choices=("cpu", "hybrid"), default="cpu",
                        help="compare against Numba CPU or the hybrid GPU solver")
    parser.add_argument("--mixed", action="store_true", help="use FP32 intermediate lattice and check physical outputs")
    parser.add_argument("--order", choices=("alternate", "grouped"), default="alternate",
                        help="alternate backends or time consecutive solves on each after its warm-up")
    parser.add_argument("--min-speedup", type=float, help="fail if median speedup is below this target")
    parser.add_argument("--nu", type=float, default=0.)
    parser.add_argument("--sample_len", type=int, default=6)
    parser.add_argument("--dw", type=float, default=.25)
    parser.add_argument("--maxit", type=int, default=200)
    parser.add_argument("--seed", type=Path)
    a = parser.parse_args(argv)
    if min(a.repeat, a.sample_len, a.dw, a.maxit) <= 0:
        parser.error("expected positive repeat count, grid sizes and iteration count")
    os.environ["IPT_BACKEND"] = "numba"
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external" / "tbg-ipt" / "src")]
    import cupy as cp
    from thf import TERMS

    if a.baseline == "hybrid":
        from ipt_gpu import solve_hybrid, solve_resident

        solvers = {"hybrid": solve_hybrid, "gpu": solve_resident}
    else:
        from dmft_ipt import solve
        from ipt_gpu import solve_gpu

        solvers = {"cpu": solve, "gpu": solve_gpu}

    if a.mixed:
        from ipt_gpu import solve_resident
        solvers["gpu"] = partial(solve_resident, mixed=True)
    cp.cuda.Device(a.device).use()
    device = cp.cuda.runtime.getDeviceProperties(a.device)["name"].decode()
    times = {key: [] for key in solvers}
    if a.order == "grouped":
        order = [a.baseline] * a.repeat + ["gpu"] * a.repeat
    else:
        order = [key for i in range(a.repeat)
                 for key in ((a.baseline, "gpu") if i % 2 == 0 else ("gpu", a.baseline))]
    errors = {}
    reference = None
    settings = dict(sample_len=a.sample_len, dw=a.dw, seed=a.seed, mix=-1., rng_seed=1, verbose=False)
    for key in order:
        solver = solvers[key]
        if not times[key]:
            solver(a.nu, maxit=1, **settings)
        # Both implementations synchronize and return NumPy arrays.
        start = perf_counter()
        r = solver(a.nu, maxit=a.maxit, **settings)
        times[key].append(perf_counter() - start)
        if not r["converged"] or not abs(r["nu"] - a.nu) < 1e-4:
            raise RuntimeError(f"{key} did not converge to the requested filling")
        # Both schedules start with the baseline. All repeats use the same RNG seed.
        if reference is None:
            reference = r
        (compare_mixed if a.mixed else compare)(r, reference, errors)
    medians = {key: statistics.median(t) for key, t in times.items()}
    speedup = medians[a.baseline] / medians["gpu"]
    cpu_threads = numba.get_num_threads() if a.baseline == "cpu" else None
    print(json.dumps(dict(device=device, cupy=cp.__version__, cpu_threads=cpu_threads,
                          terms=sorted(TERMS), settings=vars(a), iterations=len(r["hist"]),
                          seconds=times, median_seconds=medians,
                          speedup=speedup, max_abs_error={k: v for k, v in errors.items() if not k.endswith("_relative_l2")},
                          relative_l2={k: v for k, v in errors.items() if k.endswith("_relative_l2")}),
                     indent=2, default=str))
    if a.min_speedup is not None and speedup < a.min_speedup:
        sys.exit(f"Median speedup {speedup:.2f}x below target {a.min_speedup:g}x")


if __name__ == "__main__":
    main()
