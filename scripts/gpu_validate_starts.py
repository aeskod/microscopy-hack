"""Paired CPU/GPU audit of the control map's nu=0.9 and nu=1.8 points."""
import argparse
import csv
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MAP = "th1.06_xi10_eps6"
TARGETS = (.9, 1.8)
HISTORY_COLUMNS = ("iteration", "mu", "mu_tilde", "nf_new", "n0", "nn",
                   "a", "residual_sig", "residual_dm", "nu")
SEED_FIELDS = ("w", "dm", "sig", "mu")


def rel_l2(actual, expected):
    actual = np.asarray(actual, dtype=np.complex128)
    expected = np.asarray(expected, dtype=np.complex128)
    if actual.shape != expected.shape:
        raise ValueError("Mismatched spectrum shapes")
    difference = np.linalg.norm(actual - expected)
    magnitude = np.linalg.norm(expected)
    if np.isfinite(difference) and np.isfinite(magnitude):
        if magnitude:
            return float(difference / magnitude)
        if not difference:
            return 0.
    return None


def extracted(result):
    local = np.asarray(result["Gloc"])
    return dict(w=result["w"], A_f=-local[:, 8:].imag.sum(axis=1)/np.pi,
                A_c=-local[:, :8].imag.sum(axis=1)/np.pi,
                mu=float(result["mu"]), n_f=float(result["nf"]), sigma=result["sig"])


def compare(result, reference):
    np.testing.assert_array_equal(result["w"], reference["w"])
    return {k + "_rel_l2": rel_l2(result[k], reference[k]) for k in ("A_f", "A_c", "sigma")} | {
        k + "_delta": float(result[k] - reference[k]) for k in ("mu", "n_f")
    }


def official_slice(archive, target):
    offsets = np.abs(np.asarray(archive["nu"]) - target)
    hits = np.flatnonzero(offsets < 1e-4)
    if len(hits) != 1:
        raise ValueError(f"Expected one official filling within 1e-4 of {target}")
    pos = hits[0]
    return {k: archive[k][pos] for k in ("nu", "A_f", "A_c", "mu", "n_f", "sigma")} | {
        "w": archive["w"]
    }


def read_checkpoint(path, w, params):
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["w"], w)
        if not bool(archive["converged"]) or list(archive["terms"]) != ["lmf"]:
            raise ValueError(f"Expected a converged lmf checkpoint at {path}")
        if json.loads(str(archive["params_json"])) != params:
            raise ValueError(f"Model parameter mismatch at {path}")
        return {k: archive[k] for k in SEED_FIELDS}, float(archive["nu"])


def average(left, right):
    np.testing.assert_array_equal(left["w"], right["w"])
    return {"w": left["w"]} | {k: .5*(left[k]+right[k]) for k in ("dm", "sig", "mu")}


def seed_path(directory, nu):
    return directory / f"nu_{nu:+.2f}.npz"


def prepare_starts(args, w, params):
    starts, sources = {}, {}
    for target in TARGETS:
        starts[target] = {"cold": None}
        sources[target] = {"cold": []}
        for label, directory, nu in (
            ("left", args.cpu_dir, target-.1), ("right", args.cpu_dir, target+.1),
            ("gpu_right", args.gpu_dir, target+.1),
        ):
            if label == "gpu_right" and target != 1.8:
                continue
            path = seed_path(directory, nu)
            seed, actual_nu = read_checkpoint(path, w, params)
            if abs(actual_nu - nu) >= 1e-4:
                raise ValueError(f"Checkpoint filling mismatch at {path}")
            starts[target][label] = seed
            sources[target][label] = [dict(path=str(path), nu=actual_nu,
                                           sha256=hashlib.sha256(path.read_bytes()).hexdigest())]
        starts[target]["average"] = average(starts[target]["left"], starts[target]["right"])
        sources[target]["average"] = sources[target]["left"] + sources[target]["right"]
    return starts, sources


def matrix(target, ones_only=False):
    primary = ["left", "right", "average"] + (["gpu_right"] if target == 1.8 else [])
    for start in ["cold", *primary]:
        yield start, "one", 2002, 1, True
        if not ones_only:
            paired_cpu = start != "cold" or target == .9
            yield start, "long", 2002, 150, paired_cpu
    if not ones_only:
        # Cross-check the ordinary fixed-alpha parallel path, and probe retry
        # sensitivity with preregistered sequences for both directions.
        yield "left", "fixed", 2002, 150, True
        if target == 1.8:
            yield "right", "fixed", 2002, 150, True
            for start in ("left", "right", "average", "gpu_right"):
                for seed in (2000, 2001):
                    yield start, "retry_probe", seed, 150, False
            yield "right", "retry_cpu", 2000, 150, True
        yield ("right" if target == 1.8 else "left"), "repeat", 2002, 150, True


def solve_case(args, target, start, options):
    cpu, fp64, mixed, accelerated = args.solvers
    label, phase, rng, maxit, paired_cpu = options
    fixed = phase == "fixed"
    amix = (.1, .1) if fixed else (.03, .15)
    common = dict(T=args.temperature, sample_len=6, wmax=float(args.w[-1]),
                  dw=float(args.w[1]-args.w[0]), eta=.25, eta_s=0., verbose=False,
                  tol_sig=5e-3, tol_dm=5e-4, gamma_c=1., maxit=maxit, mix=.1 if fixed else -1.,
                  rng_seed=rng, amix=amix)
    result, records = {}, []
    for backend, solver in (("cpu", cpu), ("fp64", fp64), ("mixed", mixed), ("accelerated", accelerated)):
        if backend == "cpu" and not paired_cpu:
            continue
        record = dict(target_nu=target, official_nu=float(args.reference[target]["nu"]),
                      start=label, phase=phase, backend=backend, rng_seed=rng, maxit=maxit,
                      mix=common["mix"], amin=amix[0], amax=amix[1])
        try:
            resolved = solver(target, seed=args.seed_files[(target, label)] if backend == "cpu" else start,
                              **common)
            vals, hist = extracted(resolved), resolved["hist"]
            if not (np.isfinite(hist).all() and all(np.isfinite(v).all() for v in vals.values())):
                raise FloatingPointError("Non-finite solver output")
            result[backend] = vals, hist
            record.update(solver_converged=bool(resolved["converged"]),
                          converged=bool(resolved["converged"] and abs(resolved["nu"]-target) < 1e-4),
                          iterations=len(hist), actual_nu=float(resolved["nu"]),
                          mu=vals["mu"], n_f=vals["n_f"],
                          dsig=float(hist[-1, 7]), ddm=float(hist[-1, 8]), error=None)
            for k, v in compare(vals, args.reference[target]).items():
                record["official_" + k] = v
            if "cpu" in result:
                baseline, cpu_hist = result["cpu"]
                for k, v in compare(vals, baseline).items():
                    record["cpu_" + k] = v
                steps = min(len(hist), len(cpu_hist))
                delta = np.abs(hist[:steps, 1:] - cpu_hist[:steps, 1:])
                for i, k in enumerate(HISTORY_COLUMNS[1:]):
                    record["first_step_delta_" + k] = float(delta[0, i])
                differs = np.flatnonzero(delta[:, 0] > 1e-2)
                record["cpu_first_step_mu_diff_gt_0p01_meV"] = int(differs[0])+1 if len(differs) else None
            if phase == "repeat":
                prior = args.repeats.get((target, label, backend))
                record["repeat_history_equal"] = None
                if prior is not None:
                    for k, v in compare(vals, prior[0]).items():
                        record["repeat_" + k] = v
                    record["repeat_history_equal"] = np.array_equal(hist, prior[1])
            elif phase == "long" and label == ("right" if target == 1.8 else "left"):
                args.repeats[(target, label, backend)] = vals, hist
        except (ValueError, FloatingPointError, ZeroDivisionError, SystemError) as exc:
            record.update(converged=False, error=f"{type(exc).__name__}: {exc}")
        records.append(record)
        observed = record.get("official_A_f_rel_l2")
        print(f"{target:g} {label} {phase} {backend} {record.get('iterations')} "
              f"{record['converged']} Af_L2={observed}", flush=True)
    histories = {k: v[1].tolist() for k, v in result.items()}
    return records, histories


def secant_probe(target, start, temperature):
    """Trace the unmodified CUDA trial kernels and original CPU filling search."""
    from types import SimpleNamespace

    import cupy as cp
    import dmft_ipt
    import thf
    from lattice import Lattice
    from ipt_gpu.resident import Resident, _initialize

    w = start["w"]
    beta = 1./(thf.KB*temperature)
    ks, weights = thf.sample_BZ_direct(6)
    lattice = Lattice(ks, weights, thf.SBhamiltonian(), w, beta, 1.)
    nf = float(np.trace(start["dm"][8:, 8:]).real/4)
    mu0 = float(start["mu"])
    mf = thf.mean_field_terms(dict(up=start["dm"], down=start["dm"]), "up")
    trace = {"cpu": []}

    def traced(mu, *args, **kwargs):
        result = lattice.green_sum(mu, *args, **kwargs)
        trace["cpu"].append(dict(mu=float(mu), nu=float(result["nu"])))
        return result

    cpu_mu, _ = dmft_ipt.find_mu(SimpleNamespace(green_sum=traced), target, start["sig"], mf, nf, mu0)
    roots = {"cpu": float(cpu_mu)}
    for name, mixed, accelerated in (("fp64", False, False), ("mixed", True, False),
                                     ("accelerated", True, True)):
        trace[name] = []
        ws = Resident(6, w, beta, 1., mixed, accelerated)
        _initialize(ws, target, start, w, beta, 1., 1, 5e-3, 5e-4, .25)
        trial = ws.lattice + (np.int32(ws.occ), ws.state, ws.sig, ws.partial)
        with ws.stream:
            ws.state.set(ws.host[:len(ws.state)], stream=ws.stream)
            ws.sig.set(ws.host[len(ws.state):len(ws.state)+2*len(w)].view("D"), stream=ws.stream)
            state = ws.state.get()
            for _ in range(32):
                mu = float(state[0])
                if mixed:
                    ws.kernels["prepare_diag"](((len(w)+31)//32,), (32,),
                                               (ws.state, ws.w, ws.sig, np.int32(len(w)), ws.diag))
                    ws.kernels["trial_float"](((ws.occ+3)//4,), (128,), trial + (ws.diag,))
                else:
                    ws.kernels["filling"](((ws.occ+3)//4,), (128,), trial)
                ws.kernels["advance"]((1,), (256,), (ws.state, ws.partial, np.int32(ws.occ),
                                                      np.float64(ws.tail), np.int32(-1)))
                state = ws.state.get()
                trace[name].append(dict(mu=mu, nu=float(state[12])))
                if state[11] == 1.:
                    break
        roots[name] = mu

    # Evaluate every reported root through the same CPU lattice with the
    # untouched starting self-energy. This excludes the final lattice pass.
    cpu_filling = {
        mode: float(lattice.green_sum(mu, start["sig"], mf, nf, full_c=False)["nu"])
        for mode, mu in roots.items()
    }
    return dict(target_nu=target, roots_meV=roots, cpu_filling_at_roots=cpu_filling, trace=trace)


def fixed_parallel_probe(starts, temperature):
    """Compare concurrent and serial execution with identical fixed mixing."""
    from ipt_gpu import parallel, solve_accelerated

    w = starts[.9]["left"]["w"]
    options = dict(T=temperature, sample_len=6, wmax=float(w[-1]), dw=float(w[1]-w[0]),
                   eta=.25, eta_s=0., maxit=150, mix=.1)
    rows = []
    for direction in ("left", "right"):
        batch = {}

        def load(targets):
            return [starts[target][direction] for target in targets]

        parallel.solve_group(TARGETS, load, **options, on_result=batch.__setitem__)
        for target, result in batch.items():
            if isinstance(result, Exception):
                rows.append(dict(target_nu=target, start=direction, error=str(result)))
                continue
            serial = solve_accelerated(target, **options, amix=(.1, .1), verbose=False,
                                       seed=starts[target][direction])
            equal = {k: np.array_equal(result[k], serial[k]) for k in serial}
            rows.append(dict(target_nu=target, start=direction, iterations=len(result["hist"]),
                             converged=bool(result["converged"] and abs(result["nu"]-target) < 1e-4),
                             fields_exact=equal))
    return rows


def replay_saved(args, params, args_pairs, solve):
    """Replay explicitly supplied right starts and check the saved result bitwise."""
    with np.load(args.replay_saved, allow_pickle=False) as archive:
        saved = {k: archive[k] for k in ("hist", "sig", "Gloc")}
    nu = 1.8
    options = dict(T=args.temperature, sample_len=6, wmax=float(args.w[-1]),
                   dw=float(args.w[1]-args.w[0]), mix=-1., rng_seed=2002,
                   amix=(.03, .15), eta=.25, maxit=150, verbose=False)
    rows = []
    for directory in args_pairs:
        path = seed_path(directory, 1.9)
        seed, actual_nu = read_checkpoint(path, args.w, params)
        if abs(actual_nu - 1.9) >= 1e-4:
            raise ValueError(f"Checkpoint filling mismatch at {path}")
        result = solve(nu, seed=seed, **options)
        match = {k + "_exact": np.array_equal(result[k], v) for k, v in saved.items()}
        rows.append(dict(seed=str(path), seed_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         actual_nu=float(result["nu"]), iterations=len(result["hist"]),
                         converged=bool(result["converged"] and abs(result["nu"]-nu) < 1e-4),
                         **match, **compare(extracted(result), args.reference[nu])))
    return dict(reference_saved=str(args.replay_saved), target_nu=nu, backend="GPU resident FP64",
                kwargs=options, rows=rows)


def write_report(out, metadata, rows, histories):
    report = out / "paired.json.partial"
    report.write_text(json.dumps(dict(metadata=metadata, cases=rows, histories=histories),
                                 indent=2, allow_nan=False) + "\n")
    report.replace(out / "paired.json")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    table = out / "paired.csv.partial"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    table.replace(out / "paired.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.environ.get("CASCADE_HUNTERS_DATA"), type=Path,
                        help="absolute path to Cascade Hunters snapshot")
    parser.add_argument("--cpu-dir", type=Path, required=True, help="saved original CPU sweep")
    parser.add_argument("--gpu-dir", type=Path, required=True, help="saved mixed sweep for alternate right checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=12)
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--ones-only", action="store_true", help="stop after one-iteration checks")
    phases.add_argument("--probe-only", action="store_true", help="trace the first filling search from both left starts")
    phases.add_argument("--replay-saved", type=Path, help="saved FP64 result to replay at nu=1.8")
    parser.add_argument("--right-directory", type=Path, action="append", default=[],
                        help="with --replay-saved, read the right seed from this directory; repeatable")
    args = parser.parse_args(argv)
    if not args.data or not args.data.is_absolute() or args.cpu_threads < 1:
        parser.error("--data requires an absolute path and --cpu-threads must be positive")
    source_path = args.data / "theory/ipt" / (MAP + ".npz")
    with np.load(source_path, allow_pickle=False) as source:
        raw_params = str(source["params_json"])
        params = json.loads(raw_params)
        args.w, args.temperature = source["w"], float(source["T_K"])
        args.reference = {n: official_slice(source, n) for n in TARGETS}
    expected_w = np.arange(len(args.w))*float(args.w[1]-args.w[0]) + float(args.w[0])
    np.testing.assert_array_equal(args.w, expected_w)
    if not args.replay_saved:
        starts, sources = prepare_starts(args, args.w, params)
    elif not args.right_directory:
        parser.error("--replay-saved requires --right-directory")
    args.out.mkdir(parents=True, exist_ok=False)
    params_file = args.out / "params.json"
    params_file.write_text(raw_params)
    env = dict(IPT_PARAMS=str(params_file.resolve()), IPT_TERMS="lmf",
               IPT_U=str(params["thf"]["U"]), IPT_U2=str(params["thf"]["U2"]),
               IPT_T0="0", IPT_BACKEND="numba", IPT_NPROC=str(args.cpu_threads))
    os.environ.update(env)
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external/tbg-ipt/src")]
    import cupy as cp
    import dmft_ipt
    from ipt_gpu import solve_accelerated, solve_resident

    cp.cuda.Device(args.device).use()
    args.solvers = (dmft_ipt.solve, solve_resident, partial(solve_resident, mixed=True), solve_accelerated)
    if args.probe_only:
        probes = [secant_probe(target, starts[target]["left"], args.temperature) for target in TARGETS]
        (args.out / "secant_probe.json").write_text(json.dumps(
            dict(temperature=args.temperature, seed_sources=sources, probes=probes,
                 fixed_parallel=fixed_parallel_probe(starts, args.temperature)),
            indent=2, allow_nan=False) + "\n")
        return 0
    if args.replay_saved:
        replay = replay_saved(args, params, args.right_directory, solve_resident)
        (args.out / "known_branch.json").write_text(json.dumps(replay, indent=2, allow_nan=False) + "\n")
        return 0
    args.repeats = {}
    rows, traces = [], []
    args.seed_files = {}
    for target, cases in starts.items():
        for label, seed in cases.items():
            path = None
            if seed is not None:
                path = args.out / f"seed_{target:.2f}_{label}.npz"
                np.savez(path, **seed)
            args.seed_files[(target, label)] = path
    plan = [(target, case) for target in (1.8, .9) for case in matrix(target, args.ones_only)]
    meta = dict(source=str(source_path), source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                settings=env, T=args.temperature, w=dict(min=float(args.w[0]), max=float(args.w[-1]),
                                                         count=len(args.w), dw=float(args.w[1]-args.w[0])),
                sample_len=6, gamma_c=1., eta=.25, eta_s=0., tol_sig=5e-3, tol_dm=5e-4,
                seed_sources=sources, history_columns=HISTORY_COLUMNS,
                gpu=cp.cuda.runtime.getDeviceProperties(args.device)["name"].decode(),
                cases_planned=len(plan), cases_completed=0)
    for target, case in plan:
        records, histories = solve_case(args, target, starts[target][case[0]], case)
        rows.extend(records)
        traces.append(dict(target_nu=target, start=case[0], phase=case[1], rng_seed=case[2],
                           backends=histories))
        meta["cases_completed"] += 1
        write_report(args.out, meta, rows, traces)
    return 0


if __name__ == "__main__":
    sys.exit(main())
