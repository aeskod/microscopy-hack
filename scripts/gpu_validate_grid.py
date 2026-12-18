"""Validate GPU solvers against individual published Cascade Hunters maps.

A fresh process per model isolates import-time THF constants and CUDA graphs.
No published spectra, densities, chemical potentials or self-energies are used
to initialize, rank or retry solutions.
"""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace

import numpy as np

if __package__:
    from .download_data import DATA
else:
    from download_data import DATA


ROOT = Path(__file__).resolve().parents[1]
CONTROL = "th1.06_xi10_eps6"
PILOT = [CONTROL, "th1.00_w0.7_xi10_eps10", "th1.10_xi10_eps4", "th1.04_w0.9_xi10_eps4",
         "th1.06_w0.7_xi10_eps4", "th1.10_w0.9_xi10_eps10"]
OPTIONS = dict(sample_len=6, eta=.25, eta_s=0., amin=.05, amax=.2, retries=2, maxit=200,
               maxit_try=100, step=.1)
MODES = ("fp64", "mixed", "accelerated", "reverse", "parallel")
PAIRS = (("fp64","mixed"), ("fp64","accelerated"), ("fp64","parallel"),
         ("mixed","reverse"), ("mixed","accelerated"), ("mixed","parallel"), ("accelerated","parallel"))


def targets_from_nu(nu):
    # Archive nu is the attained filling. Recover nominal sweep targets only
    # when each is uniquely identified within the solver's search tolerance.
    nodes = np.round(nu, 1) + 0.
    if (nu.ndim != 1 or not len(nu) or not np.all(np.abs(nu-nodes) < 1e-4)
            or not np.all(np.diff(nodes) > 0) or nodes[0] != 0):
        raise ValueError("Unexpected filling grid")
    return nodes.tolist()


def load_map(path):
    with np.load(path, allow_pickle=False) as archive:
        r = {k: archive[k] for k in ("w","nu","A_f","A_c","mu","n_f","params_json","T_K","solver")}
    targets = targets_from_nu(r["nu"])
    w = r["w"]
    if w.ndim != 1 or not 3 <= len(w) <= 4096 or w[-1] <= 0 or not np.allclose(
            w, np.linspace(-w[-1], w[-1], len(w)), rtol=0, atol=1e-10):
        raise ValueError("Unsupported frequency grid")
    if "mean field lmf" not in str(r["solver"]) or "no U2, t0=0" not in str(r["solver"]):
        raise ValueError("Unsupported solver declaration")
    for key in ("A_f","A_c","mu","n_f"):
        shape = (len(targets), len(w)) if key.startswith("A_") else (len(targets),)
        if r[key].shape != shape or not np.isfinite(r[key]).all():
            raise ValueError(f"Bad reference {key}")
    args = SimpleNamespace(**OPTIONS, T=float(r["T_K"]), wmax=float(w[-1]), dw=float(w[1]-w[0]))
    return r, targets, args


def valid(r, target):
    return (r is not None and bool(r["converged"]) and abs(float(r["nu"])-target)<1e-4
            and all(np.isfinite(r[k]).all() for k in ("sig","dm","Gloc","hist","mu","nf")))


def observables(r):
    g = r["Gloc"].imag
    return dict(A_f=-g[:,8:].sum(axis=1)/np.pi, A_c=-g[:,:8].sum(axis=1)/np.pi,
                mu=float(r["mu"]), n_f=float(r["nf"]), nu=float(r["nu"]))


def distance(left, right):
    out = {}
    for k in ("A_f","A_c"):
        base = np.asarray(left[k], dtype=np.float64)
        delta = np.asarray(right[k], dtype=np.float64)-base
        denom, diff = float(base@base), float(delta@delta)
        out[k] = (diff/denom)**.5 if denom else None
        out[k+"_ref2"], out[k+"_err2"] = denom, diff
    for k in ("mu","n_f","nu"):
        out["d_"+k] = float(right[k]-left[k])
    return out


def fingerprint(r):
    h = hashlib.sha256()
    for k in ("w","nu","mu","nf","dm","sig","Gloc","hist","converged","attempt"):
        h.update(np.asarray(r[k]).tobytes())
    h.update(str(r.get("seed_from","")).encode())
    return h.hexdigest()


def diagnostic(r, t):
    if r is None:
        return dict(ok=False)
    h = r["hist"]
    return dict(ok=valid(r,t), converged=bool(r["converged"]), nu=float(r["nu"]), mu=float(r["mu"]),
                n_f=float(r["nf"]), iterations=len(h), dsig=float(h[-1,7]), ddm=float(h[-1,8]),
                attempt=int(r["attempt"]), fill=r.get("seed_from",""), sha=fingerprint(r))


def solve_one(solver, args, target, seed, trace, initial=None):
    from simulate_gpu import solve_with_retries
    def record(*pos, **kw):
        try:
            if initial is not None and kw["rng_seed"] is None:
                if isinstance(initial, Exception):
                    raise initial
                r = initial
            else:
                r = solver(*pos, **kw)
        except (FloatingPointError,ValueError,ZeroDivisionError,SystemError) as exc:
            trace.append(dict(rng=kw["rng_seed"], error=str(exc)))
            raise
        trace.append(dict(rng=kw["rng_seed"], ok=valid(r,target), it=len(r["hist"]),
                          dsig=float(r["hist"][-1,7]), ddm=float(r["hist"][-1,8])))
        return r
    try:
        return solve_with_retries(record, args, target, seed)
    except RuntimeError as e:
        if not str(e).startswith("All attempts failed"):
            raise
        return None


def fill(points, solver, args, log):
    # Same geometric rule as simulate_gpu.fill_missing, with in-memory seeds.
    for t in sorted(points, reverse=True):
        if valid(points[t],t):
            continue
        hi, lo = round(t+.1,1), round(t-.1,1)
        if not valid(points.get(hi),hi):
            continue
        right, left = points[hi], points.get(lo)
        seeds = [("right", right)]
        if valid(left,lo):
            avg = {k: .5*(right[k]+left[k]) for k in ("sig","dm","mu")}
            seeds.append(("avg",dict(w=right["w"], **avg)))
        choices = []
        for tag, seed in seeds:
            rng = 2000+len(choices)
            try:
                r = solver(t, args.T, args.sample_len, args.wmax, args.dw, seed=seed, maxit=150,
                           verbose=False, mix=-1, eta=args.eta, eta_s=args.eta_s, amix=(.03,.15), rng_seed=rng)
            except (FloatingPointError, ValueError, ZeroDivisionError, SystemError) as exc:
                log[t].append(dict(fill=tag, rng=rng, error=str(exc)))
                continue
            log[t].append(dict(fill=tag, rng=rng, ok=valid(r,t), it=len(r["hist"])))
            if valid(r,t):
                r.update(seed_from=tag, attempt=-1)
                choices.append(r)
        if choices:
            ref = right["Gloc"][:,8:].imag.sum(1)
            points[t] = min(choices, key=lambda r: abs(r["Gloc"][:,8:].imag.sum(1)-ref).max())


def sweep(mode, targets, args, mixed=None):
    import dmft_ipt
    from ipt_gpu import solve_resident, solve_accelerated, parallel
    dmft_ipt.rng.bit_generator.state = np.random.default_rng(1).bit_generator.state
    trace = {t: [] for t in targets}
    points = {}
    if mode == "parallel":
        # Stability test only. Each seed is an independently computed GPU
        # mixed solution at the SAME T. Never inject any archive observables.
        available = [t for t in targets if valid(mixed[t], t)]
        points = dict.fromkeys(targets)
        for t in targets:
            if t not in available:
                trace[t].append(dict(error="missing converged mixed seed"))
        def complete(t, first):
            points[t] = solve_one(solve_accelerated,args,t,mixed[t],trace[t],first)
        for start in range(0,len(available),parallel._MAX_STREAMS):
            ts = available[start:start+parallel._MAX_STREAMS]
            parallel.solve_group(ts, lambda chunk:[mixed[t] for t in chunk], T=args.T,
                                 sample_len=args.sample_len, wmax=args.wmax, dw=args.dw,
                                 eta=args.eta, eta_s=args.eta_s, maxit=args.maxit_try,
                                 mix=(args.amin*args.amax)**.5, on_result=complete)
        return points, trace
    solver = solve_accelerated if mode=="accelerated" else partial(solve_resident, mixed=mode!="fp64")
    seed = None
    order = targets
    if mode == "reverse":
        order = targets[::-1]
        if valid(mixed[order[0]],order[0]):
            seed = mixed[order[0]]
    for t in order:
        points[t] = solve_one(solver,args,t,seed,trace[t])
        # Follow upstream continuation including an unconverged best attempt.
        # If all attempts raised, the next point starts afresh.
        seed = points[t]
    if mode != "reverse":
        fill(points, solver, args, trace)
    return points, trace


def run_model(path, output, repeats):
    started = perf_counter()
    r, targets, args = load_map(path)
    config = json.loads(str(r["params_json"]))
    for k in list(os.environ):
        if k.startswith("IPT_") and k != "IPT_NPROC":
            os.environ.pop(k)
    sys.path[:0] = [str(ROOT/"src"),str(ROOT/"external/tbg-ipt/src"),str(ROOT/"scripts")]
    with tempfile.TemporaryDirectory() as d:
        params = Path(d)/"model.json"
        params.write_text(str(r["params_json"]))
        os.environ.update(IPT_PARAMS=str(params), IPT_TERMS="lmf")
        import cupy as cp
        import thf
        from ipt import grid
        if (thf.TERMS != {"lmf"} or thf.T0 or json.loads(thf.PARAMS_JSON)!=config
                or not np.array_equal(grid(args.wmax,args.dw),r["w"])):
            raise ValueError("Active THF configuration or grid differs from archive")
        data = dict(name=path.stem, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    settings=vars(args), solver=str(r["solver"]), params=config, targets=targets,
                    device=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
                    cupy=cp.__version__, numpy=np.__version__, rows=[], times={})
        rows = {t: dict(target=t, ref_nu=float(r["nu"][i]), ref_mu=float(r["mu"][i]),
                        ref_nf=float(r["n_f"][i]), modes={}, pairs={}) for i,t in enumerate(targets)}
        series = {}
        for mode in MODES:
            tick = perf_counter()
            points, log = sweep(mode,targets,args,series.get("mixed"))
            series[mode] = points
            for i,t in enumerate(targets):
                info = diagnostic(points[t], t)
                info["log"] = log[t]
                if points[t] is not None:
                    if not np.array_equal(points[t]["w"],r["w"]):
                        raise ValueError("Frequency grid mismatch")
                    truth = {k:r[k][i] for k in ("A_f","A_c","mu","n_f","nu")}
                    info["official"] = distance(truth,observables(points[t]))
                rows[t]["modes"][mode] = info
            if mode in repeats:
                again, _ = sweep(mode,targets,args,series.get("mixed"))
                for t in targets:
                    p,q = points[t],again[t]
                    item = rows[t]["modes"][mode]
                    item["repeat_ok"] = valid(q,t)
                    item["identical"] = (p is not None and q is not None and fingerprint(p)==fingerprint(q))
                    if p is not None and q is not None and not item["identical"]:
                        item["repeat_diff"] = distance(observables(p),observables(q))
                del again
            data["times"][mode] = round(perf_counter()-tick,3)
        for left,right in PAIRS:
            for t in targets:
                a,b = series[left][t],series[right][t]
                if valid(a,t) and valid(b,t):
                    rows[t]["pairs"][left+"__"+right] = distance(observables(a),observables(b))
        data["rows"] = list(rows.values())
        data["elapsed"] = round(perf_counter()-started,3)
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, allow_nan=False, separators=(",",":")))
        tmp.replace(output)
        print(path.stem, "valid", {m:sum(x["modes"][m]["ok"] for x in data["rows"]) for m in MODES},
              "seconds",data["elapsed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path(os.environ.get("CASCADE_HUNTERS_DATA", DATA))/"theory/ipt")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--stage",choices=["control","pilot","all"],default="control")
    parser.add_argument("--model", help=argparse.SUPPRESS)
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.model:
        if Path(a.model).name != a.model:
            parser.error("invalid model name")
        run_model(a.input/(a.model+".npz"),a.out/(a.model+".json"),
                  MODES if a.model in PILOT else ("mixed","parallel"))
        return
    names = {"control":PILOT[:1], "pilot":PILOT, "all":sorted(p.stem for p in a.input.glob("*.npz"))}[a.stage]
    if not names or (a.stage=="all" and len(names)!=86):
        parser.error("expected 86 published maps")
    failed = []
    for i,name in enumerate(names,1):
        dest = a.out/(name+".json")
        if dest.exists():
            if json.loads(dest.read_text())["sha256"] != hashlib.sha256((a.input/(name+".npz")).read_bytes()).hexdigest():
                raise ValueError("Input changed, use a fresh output directory")
            continue
        print(i,len(names),name,flush=True)
        job=subprocess.run([sys.executable, __file__, "--input", str(a.input), "--out", str(a.out), "--model",name])
        if job.returncode:
            failed.append(name)
    if failed:
        sys.exit(f"Failed maps: {failed}")


if __name__=="__main__":
    main()
