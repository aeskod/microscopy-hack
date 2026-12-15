"""Run independent, seeded points on a bounded pool of CUDA streams."""
from concurrent.futures import ThreadPoolExecutor
from math import sqrt
from time import perf_counter

from ipt_gpu import parallel, solve_accelerated

if __package__:
    from .simulate_gpu import solve_with_retries
    from .fast_checkpoints import load_seeds
    from .native_writer import native_writer, write_point
else:
    from simulate_gpu import solve_with_retries
    from fast_checkpoints import load_seeds
    from native_writer import native_writer, write_point


def warm_parallel(a):
    """Allocate device workspaces without opening any input point."""
    native_writer()
    parallel.pool(a.T, a.sample_len, a.wmax, a.dw, a.eta_s, a.maxit, parallel._MAX_STREAMS)


def parallel_forward(a, paths, verbose=False):
    if a.seed_dir is None:
        raise ValueError("Parallel sweeps require a seed map")
    native = native_writer() is not None
    if verbose:
        print("NPZ writer:", "C++" if native else "Python", flush=True)
    targets = list(paths)
    failures = []
    iterations = calls = failed_calls = 0
    solver_seconds = 0.
    limit = min(a.maxit_try, a.maxit) if a.retries else a.maxit
    # The geometric mean stays within the requested bounds and avoids
    # coupling one point's mixing to how long a different stream ran.
    mix = sqrt(a.amin*a.amax)

    def load(chunk):
        seeds = load_seeds(a.seed_dir, chunk)
        by_target.update(zip(chunk, seeds, strict=True))
        return seeds

    def complete(target, first):
        nonlocal iterations, calls, failed_calls

        def attempt(*args, **kwargs):
            nonlocal iterations, calls, failed_calls
            calls += 1
            try:
                if kwargs["rng_seed"] is None:
                    if isinstance(first, Exception):
                        raise first
                    result = first
                else:
                    result = solve_accelerated(*args, **kwargs)
            except Exception:
                failed_calls += 1
                raise
            iterations += len(result["hist"])
            return result

        result = solve_with_retries(attempt, a, target, by_target[target])
        pending.append((target, writer.submit(write_point, paths[target], target, result)))
        if verbose:
            print(f"nu {target:+.2f} | {len(result['hist'])} iterations | attempt {result['attempt']}", flush=True)

    width = parallel._MAX_STREAMS
    with ThreadPoolExecutor(max_workers=6 if native else 2) as writer:
        for start in range(0, len(targets), width):
            group = targets[start:start+width]
            by_target = {}
            pending = []
            begin = perf_counter()
            parallel.solve_group(group, load, T=a.T, sample_len=a.sample_len, wmax=a.wmax, dw=a.dw,
                                 eta=a.eta, eta_s=a.eta_s, maxit=limit, mix=mix, on_result=complete)
            solver_seconds += perf_counter() - begin
            for target, job in pending:
                if not job.result():
                    failures.append(target)
    return dict(failed_points=failures, iterations=iterations, solver_calls=calls,
                failed_solver_calls=failed_calls, solver_seconds=solver_seconds,
                writer="C++" if native else "Python", initial_mix=mix)
