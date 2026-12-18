"""Paired real-axis continuations with k integration inside the charge search and the IPT loop."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from cascade_science.radial import Hexagon
from cascade_science.radial_gpu import Integrator, RealLattice
from cascade_science.thf_reference import Lattice
from science_ipt_benchmarks import GRID
from science_ipt_replay import evaluate, rel, setup
from science_ipt_runs import CONTROL, digest, json_dump, prepare
from science_ipt_weights import write_csv


def solver(rule, tol_mu):
    """Use the unmodified upstream iteration and impurity solver with the specified lattice."""
    import dmft_ipt as cpu
    from ipt_gpu import _bind_solver

    def lattice(ks, weights, h0, w, beta, gc):
        if len(ks) != 127 or cpu.TERMS != {"lmf"} or cpu.thf.T0 != 0 or cpu.U != rule.model.u:
            raise ValueError("Need the control lmf setup")
        return RealLattice(rule, w, beta, gc)

    def mu(*args, **kwargs):
        return cpu.find_mu(*args, tol=tol_mu, **kwargs)
    return _bind_solver(Lattice=lattice, find_mu=mu)


def differences(a, b):
    def maximum(k):
        if np.shape(a[k]) != np.shape(b[k]):
            raise ValueError("Incompatible shape: "+k)
        return float(np.max(abs(a[k]-b[k])))
    return {k: maximum(k) for k in ("mu", "nu", "sig", "Gf", "Gloc", "dm", "hist")}


def curves(g):
    return -np.stack([g[:, 8:].imag.sum(1), g[:, :8].imag.sum(1)])/np.pi


def argument(z, p):
    dm, u = z["dm"], p.u
    n = np.trace(dm[8:, 8:]).real/4
    vf = 8*n-4
    vc = 2*np.trace(dm[:8, :8]).real-8
    w = z["w"]+float(z["mu"])
    return w-p.w*vc-7*u*(n-.5)-z["sig"], w-p.w*vf-p.v*vc+1j


def run(out, info, src, cfg, ref, p, rule, hi, independent, tol, options):
    import dmft_ipt as cpu
    target = info["nu"]
    solve = solver(rule, tol["mu"])
    calls = rule.calls
    result = solve(target, seed=str(src), **options)
    # sample_len=0 labels the continuous rule, not a call to sample_BZ_direct(0).
    length = rule.length or 0
    result.update(sample_len=length, radial_order=rule.order or 0)
    w = result["w"]
    beta = result["beta"]
    probe = RealLattice(hi, w, beta, 1.)
    r = evaluate(result, target, p, dict(cfg, sample_len=length), probe, independent, ref)
    f, c = argument(result, p)
    lower, upper = [q.traces(f, c) for q in (rule, hi)]
    delta = np.max(abs(upper-lower), axis=0)
    average = np.stack([upper[:, 0], .5*(upper[:, 1]+upper[:, 2])])
    err = float(np.max(abs(average-np.array(independent.green(f, c)))))
    if err > 5.e-9 or not np.isfinite([err, *delta]).all():
        raise ArithmeticError(f"Independent trace disagreement {err} at {info}")
    hmf = cpu.mean_field_terms({"up": result["dm"], "down": result["dm"]}, "up")
    ordinary = RealLattice(rule, w, beta, 1.).green_sum(result["mu"], result["sig"], hmf, result["nf"])
    if (np.max(abs(ordinary["Gloc"]-result["Gloc"])) > 1.e-10 or
            abs(ordinary["nu"]-result["nu"]) > 1.e-10):
        raise ArithmeticError("Saved-state reconstruction failed")
    with np.load(src, allow_pickle=False) as s:
        b = curves(s["Gloc"])
        a = curves(result["Gloc"])
        dmoved = result["mu"]-s["mu"]
        nshift = result["nf"]-s["nf"]
    aux = dict(delta_mu=float(dmoved), delta_n=float(nshift),
               df=rel(a[0], b[0]), dc=rel(a[1], b[1]),
               dsig_grid=rel(a[0]+.1*a[1], b[0]+.1*b[1]),
               k_max=float(max(delta)), k_check=err, calls=rule.calls-calls-2,
               steps=len(result["hist"]), order=rule.order or 0)
    for k, value in zip(("f", "a", "e", "mx", "af"), delta, strict=True):
        aux["k_"+k] = float(value)
    accurate = bool(max(delta) <= 1.e-8 and r["verified"] and r["ds"] < tol["sig"]
                    and r["dd"] < tol["dm"] and r["charge_error"] < tol["mu"])
    file = f"{info['origin']}_{info['rule']}_{target:+.2f}.npz"
    np.savez_compressed(out/file, **result)
    return dict(**info, **{k: v for k, v in r.items() if k != "nu"}, **aux, accurate=accurate,
                file=file, sha256=digest(out/file))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", type=Path, default=Path("outputs/runs/control"))
    ap.add_argument("--origins", nargs="+", choices=("cpu", "fp64"), default=["cpu", "fp64"])
    ap.add_argument("--order", type=int, default=480)
    ap.add_argument("--maxit", type=int, default=200)
    ap.add_argument("--mix", type=float, default=.2)
    ap.add_argument("--targets", type=float, nargs="+", default=GRID.tolist())
    ap.add_argument("--tight", action="store_true")
    ap.add_argument("--check-cpu", action="store_true")
    a = ap.parse_args()
    if (not .01 <= a.mix <= .5 or not 4 <= a.maxit <= 1500 or not 36 <= a.order <= 2048
            or not set(a.targets) <= set(GRID) or len(set(a.targets)) != len(a.targets)
            or len(set(a.origins)) != len(a.origins) or (a.check_cpu and 1.8 not in a.targets)):
        ap.error("Invalid feedback design")
    cfg, p, ref = setup(a.source)
    import dmft_ipt as cpu
    if cfg["model"] != CONTROL or cfg["sample_len"] != 6 or cfg["width"] != 300 or cpu.TERMS != {"lmf"}:
        raise ValueError("Use the scalar reference map")
    params = (a.source/"params.json").read_text()
    jobs = []
    w = cpu.grid(300., cfg["dw"])
    inputs = {str(f): digest(f) for f in (a.source/"params.json", a.source/"run.json")}
    for origin in a.origins:
        hashes = json.loads((a.source/(origin+".json")).read_text())
        for nu in a.targets:
            path = a.source/origin/f"nu_{nu:+.2f}.npz"
            inputs[str(path)] = digest(path)
            with np.load(path, allow_pickle=False) as s:
                if (inputs[str(path)] != hashes[path.name]["sha256"] or str(s["params_json"]) != params
                        or not np.array_equal(s["w"], w) or float(s["T"]) != cfg["T"]
                        or float(s["eta"]) != cfg["eta"] or float(s["gamma_c"]) != 1.
                        or int(s["sample_len"]) != 6 or s["terms"].tolist() != ["lmf"]):
                    raise ArithmeticError("Seed provenance mismatch")
            jobs.append((origin, nu, path))
    rules = {"vertices": (Integrator(p, length=6), Integrator(p, length=6), Lattice.build(p, 6)),
             "radial": (Integrator(p, order=a.order), Integrator(p, order=2*a.order),
                        Hexagon(p, 2*a.order, False))}
    scale = .01 if a.tight else 1.
    tol = dict(mu=1.e-4*scale, sig=.005*scale, dm=.0005*scale)
    options = dict(T=cfg["T"], sample_len=6, dw=cfg["dw"], eta=cfg["eta"], mix=a.mix,
                   tol_sig=tol["sig"], tol_dm=tol["dm"], maxit=a.maxit, verbose=False)
    prepare(a.out, inputs=inputs, model=CONTROL, order=a.order, origins=a.origins, options=options,
            targets=a.targets, tol=tol, check_cpu=a.check_cpu, rng=None)
    rows, errors, checks = [], [], []
    for origin, nu, path in jobs:
        if a.check_cpu and nu == 1.8:
            opt = dict(options, maxit=4, tol_sig=.005, tol_dm=.0005, seed=str(path))
            baseline = cpu.solve(nu, **opt)
            control = solver(rules["vertices"][0], 1.e-4)(nu, **opt)
            delta = differences(baseline, control)
            checks.append(dict(origin=origin, target=nu, **delta))
            print("four steps", origin, delta, flush=True)
            if max(delta.values()) > 1.e-5:
                raise ArithmeticError("Check one-step and four-step conditioning")
        for label, group in rules.items():
            info = dict(origin=origin, nu=nu, rule=label)
            try:
                row = run(a.out, info, path, cfg, ref, p, *group, tol, options)
            except (ValueError, FloatingPointError, ZeroDivisionError) as e:
                if not any(t in str(e) for t in ("mut", "mu~", "IPT self-energy", "f(a)", "divide by zero")):
                    raise
                errors.append(dict(info, reason=str(e)))
                print("failed", info, str(e), flush=True)
                continue
            print(origin, nu, label, *[row[k] for k in ("steps", "verified", "accurate", "delta_mu",
                                                       "k_max", "k_check")], flush=True)
            rows.append(row)
    if checks:
        write_csv(a.out/"cpu.csv", checks)
    if not rows or len(rows)+len(errors) != len(jobs)*2:
        raise ArithmeticError("Missing pairs")
    write_csv(a.out/"replay.csv", rows)
    json_dump(a.out/"errors.json", errors)
    print(Counter((r["origin"], r["rule"], r["accurate"]) for r in rows), flush=True)


if __name__ == "__main__":
    main()
