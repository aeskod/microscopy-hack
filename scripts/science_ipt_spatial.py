"""k integration at fixed imaginary-axis solutions and synthetic retarded probe arguments."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from cascade_science.hexagon_rules import OUTER, RULES, boundary, sums
from cascade_science.radial import Hexagon
from cascade_science.thf_reference import Model
from science_ipt_ctcheck import read
from science_ipt_runs import KB, CONTROL, data_path, digest, prepare
from science_ipt_weights import write_csv


MODES = (0, 1, 3, 15)
ENERGIES = (-60, -20, 0, 20, 60)


def imaginary(root, name, p):
    z = 1j*(np.array(MODES)+.5)*(2*np.pi*KB*11.6)
    a, b, source = [], [], []
    for alt in (False, True):
        path = root/"continuum_retry" if alt else root/"continuum"/name
        with np.load(path/"states.npz", allow_pickle=False) as f:
            base = None if alt else f["2048"]
            for row in read(path/"steps.csv"):
                if row["model"] != name or int(row["size"]) != 2048:
                    continue
                s = f[row["index"]] if alt else base[int(row["index"])]
                a.append(z+float(row["mu_f"])-7*p.u*float(row["vf"])/8-s[list(MODES)])
                b.append(z+float(row["mu_c"])+1j)
                source.append((float(row["nu"]), int(row["start"]), int(row.get("trial", -1))))
    if not a or len(set(source)) != len(a):
        raise ValueError("Wrong imaginary-axis inputs")
    return np.array(a), np.array(b), source


def probes(path, p, height):
    """Use a causal input obtained from the nonnegative weights on the finite file window."""
    with np.load(path, allow_pickle=False) as t:
        w, nu, mu, nf = (t[k].astype(float) for k in ("w", "nu", "mu", "n_f"))
        s = t["sigma"].astype(complex)
    if not np.array_equal(w, np.arange(-1200, 1201)*.25) or np.max(s.imag) > 0:
        raise ValueError("Unexpected published frequency grid or sign")
    mass = -.25*s.imag/np.pi
    mass[:, [0, -1]] *= .5
    z = np.array(ENERGIES)+1j*height
    sigma = mass@(1/(z-w[:, None]))
    vf = 8*nf-4
    mc = mu-p.w*vf-p.v*(nu-vf)
    mf = mu-p.w*(nu-vf)
    if not np.isfinite(sigma).all() or np.max(sigma.imag) > 0:
        raise ValueError("Invalid retarded inputs")
    return (z+(mf-7*p.u*vf/8)[:, None]-sigma, z+mc[:, None]+1j,
            [(round(float(x), 1), 0, -1) for x in nu])


def assess(job):
    root, out, name, sizes, methods = job
    path = data_path()/"theory/ipt"/(name+".npz")
    with np.load(path, allow_pickle=False) as t:
        p = Model.from_params(json.loads(str(t["params_json"]))["thf"])
    records = []
    detail = {}
    for channel in ("matsubara", "h1", "h025"):
        if channel == "matsubara":
            f, c, ids = imaginary(root, name, p)
            order = 320
        else:
            f, c, ids = probes(path, p, 1. if channel == "h1" else .25)
            order = 960
        n, frequencies = f.shape
        f, c = f.ravel(), c.ravel()

        def ref(j):
            return np.column_stack(Hexagon(p, j, False).green(f, c))

        def err(x):
            return np.amax(abs(x).reshape(n, frequencies, 2), axis=(1, 2))

        target = ref(2*order)
        lower = ref(order)
        check = err(target-lower)
        lead = boundary(p, f, c, 192)
        derivative_err = err(lead-boundary(p, f, c, 96))
        series = []
        for length in sizes:
            trials = sums(p, length, f, c, methods[:-1])
            # The asymptotic correction tests a formula. It is not a positive spectral rule.
            all_values = np.concatenate([trials, trials[:, :1]-lead[:, None]/length**2], axis=1)
            errors = np.stack([err(all_values[:, j]-target) for j in range(len(methods))], axis=1)
            if not np.isfinite(errors).all():
                raise ArithmeticError("Missing value")
            series.append(errors)
        detail[channel] = np.stack(series)
        detail[channel+"_identity"] = np.array(ids)
        detail[channel+"_checks"] = np.stack((check, derivative_err, err(lead)), axis=1)
        records.append((channel, detail[channel], check, derivative_err, err(lead)))
    np.savez_compressed(out/(name+".npz"), **detail)
    return name, records


def summarize(out, all_data, sizes, methods):
    rows, reference = [], []
    for tag in sorted(all_data):
        data, check, deriv, lead = zip(*all_data[tag], strict=True)
        v = np.concatenate(data, axis=1)
        check, deriv, lead = map(np.concatenate, (check, deriv, lead))
        # Warn when the reference or the edge integration has not settled.
        stable = check <= 1.e-9
        reference.append(dict(channel=tag, n=len(check), stable=int(stable.sum()),
                              max_reference=max(check), max_boundary=max(deriv), max_lead=max(lead)))
        for l, length in enumerate(sizes):
            for j, name in enumerate(methods):
                z = v[l, :, j]
                use = stable.copy()
                if name == "vertex_asymptotic":
                    use &= deriv/length**2 < 1.e-9
                if not use.any():
                    raise RuntimeError("No resolved measurements")
                base = v[l, :, 0]
                good = (use & (base > 10*check) & (base > 1.e-13))
                q = np.quantile(z[use], [.5, .9, .99, 1.])
                rel = z[good]/base[good]
                rows.append(dict(channel=tag, length=length, rule=name, n=int(use.sum()),
                                 median=q[0], q90=q[1], q99=q[2], maximum=q[3], max_all=max(z),
                                 compared=int(good.sum()), better=int(sum(rel < 1)),
                                 median_ratio=np.median(rel) if len(rel) else None,
                                 max_ratio=max(rel, default=None), resolved=int((z[use] > 10*check[use]).sum())))
    write_csv(out/"stats.csv", rows)
    write_csv(out/"reference.csv", reference)
    for row in reference:
        print(row, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--outer", action="store_true", help="Also test corrections on outer faces only")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sizes", type=int, nargs="+", default=[6, 12, 24, 48, 96, 192, 384])
    a = ap.parse_args()
    cfg = json.loads((a.root/"continuum/run.json").read_text())["settings"]
    names = a.models or sorted(cfg["models"], key=lambda k: (k != CONTROL, k))
    if (not 1 <= a.workers <= 6 or not set(names) <= set(cfg["models"]) or len(set(names)) != len(names)
            or any(n % 2 or not 6 <= n <= 600 for n in a.sizes) or sorted(set(a.sizes)) != a.sizes):
        raise ValueError("Invalid experiment")
    paths = [data_path()/"theory/ipt"/(m+".npz") for m in names]
    folders = [a.root/"continuum_retry"]+[a.root/"continuum"/name for name in names]
    paths.extend(f/k for f in folders for k in ("steps.csv", "states.npz"))
    methods = RULES+(OUTER if a.outer else ())+("vertex_asymptotic",)
    prepare(a.out, inputs={str(p): digest(p) for p in paths}, models=names, modes=MODES, energies=ENERGIES,
            methods=methods, sizes=a.sizes, workers=a.workers, rng=None, heights=[1., .25])
    data = defaultdict(list)
    jobs = [(a.root, a.out, name, a.sizes, methods) for name in names]
    with ProcessPoolExecutor(a.workers) as pool:
        for name, tables in pool.map(assess, jobs):
            for tag, *record in tables:
                data[tag].append(record)
            print(name, [len(x[2]) for x in tables], flush=True)
    summarize(a.out, data, a.sizes, methods)


if __name__ == "__main__":
    main()
