"""Closed equilibrium line integrals on the (nu, U) plane, at fixed W,V,H0,T."""
import argparse
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from cascade_science.thf_reference import Problem
from science_ipt_axis import configuration, run as axis_run
from science_ipt_ctcheck import heldout, read
from science_ipt_ctdmft import run as trajectory
from science_ipt_maxwell import conjugate
from science_ipt_runs import CONTROL, KB, digest, prepare
from science_ipt_weights import write_csv

BETA = 1/(11.6*KB)


def shell(n):
    """Uniform counterclockwise rectangle, including each corner just once."""
    if n < 2 or n % 2:
        raise ValueError("Choose an even number of intervals per side")
    for j in range(4*n):
        side, i = divmod(j, n)
        a, b = ((i, 0), (n, i), (n-i, n), (0, n-i))[side]
        yield .5+.2*a/n, 8*b/n-4


def integrate(rows, stride=1, key="mu"):
    """Return horizontal contribution, vertical contribution, and total, in meV."""
    if len(rows) % (8*stride):
        raise ValueError("Incomplete contour")
    records = rows[::stride]
    n = len(records)//4
    coeff = np.tile([2., 4.], n//2)
    coeff = np.r_[coeff, 1.]
    coeff[0] = 1.
    coords = np.array([[float(r["nu"]), float(r["u"])] for r in records])
    origin = coords[0, 1]+4
    if not np.allclose(coords, np.array(list(shell(n)))+[0., origin], rtol=0, atol=1e-9):
        raise ValueError("Wrong contour coordinates or ordering")
    vals = np.array([[float(r[key]), float(r["X"])] for r in records])
    vals = np.vstack((vals, vals[0])).reshape(-1, 2)
    pieces = [(coeff @ vals[i*n:(i+1)*n+1])/(3*n) for i in range(4)]
    horizontal = .2*(pieces[0][0]-pieces[2][0])
    vertical = 8*(pieces[1][1]-pieces[3][1])
    return horizontal, vertical, horizontal+vertical


def total(rows, key="mu"):
    return [dict(stride=step, intervals=len(rows)//(4*step), potential=key, horizontal=a, vertical=b,
                 cycle=c, normalized=c/1.6)
            for step in [1, 2, 4, 8, 16] if not len(rows) % (8*step)
            for a, b, c in [integrate(rows, step, key)]]


def reference(out, qmc, n):
    model, lat, hashes = configuration(CONTROL, 6, qmc)
    prepare(out, model=CONTROL, intervals=n, hashes=hashes, beta=BETA, gamma=0., rng=None)
    result = []
    for i, (nu, du) in enumerate(shell(n)):
        p = replace(model, u=model.u+du)
        q = Problem(p, lat, BETA, 512, 0.)
        path = out/f"point_{i:03d}"
        prepare(path, model=CONTROL, source_sha256=hashes, parameters=asdict(p), override_u=p.u,
                length=6, targets=[nu], size=512, gamma=0., beta=BETA, convention="bare",
                start="continue", rng=None)
        axis_run(path, q, [nu], 1e-8, .25, 5, 500, "continue")
        row, = read(path/"axis.csv")
        result.append(dict(i=i, u=p.u, **row, X=conjugate(float(row["nf"]), float(row["pair"]))))
    write_csv(out/"points.csv", result)
    runs = total(result)
    write_csv(out/"totals.csv", runs)
    print("IPT", runs, flush=True)


def measure(out, qmc, ref, seed, workers, enforce, steps, average, mix):
    model, _, _ = configuration(CONTROL, 6, qmc)
    src = read(ref/"points.csv")
    if len(src) % 16:
        raise ValueError("Reference grid must contain quarter points")
    points = src[::len(src)//16]
    prepare(out, base=digest(ref/"points.csv"), seed=seed, workers=workers,
            enforce=enforce, steps=steps, average=average, intervals=4, mix=mix)
    result = []
    for i, row in enumerate(points):
        nu, u = float(row["nu"]), float(row["u"])
        folder = out/f"node_{i:02d}"
        job = argparse.Namespace(axis=ref/f"point_{int(row['i']):03d}", qmc=qmc, nu=nu, out=folder,
                                 restart=None, steps=steps, average=average, verify=6, seed=seed+1000*i,
                                 chains=8, workers=workers, blocks=10, draws=420, warm=1800, skip=48,
                                 mix=mix, scale=5, intervals=16384, frequencies=32, stride=1, support=500.,
                                 spacing=1., enforce=enforce)
        with (out/f"node_{i:02d}.log").open("x") as log, redirect_stdout(log):
            trajectory(job)
            data, _, _ = heldout(folder, qmc)
        tests = [r for r in read(folder/"steps.csv") if r["held_out"] == "True"]
        energy = np.array([conjugate(float(r["n"]), float(r["pair"])) for r in tests])
        vf = 8*data["n"]-4
        mc = data["mu_c"]+model.w*vf+model.v*(nu-vf)
        mf = data["mu_f"]+model.w*(nu-vf)
        if abs(mc-mf-data["dhartree"]) > 1.e-9:
            raise ArithmeticError("Check the static chemical potentials")
        result.append(dict(i=i, u=u, **data, mu=mc, from_f=mf, X=energy.mean(),
                           se_X=energy.std(ddof=1)/np.sqrt(len(tests))))
        print(i, nu, u, data["verified"], round(mc, 6), round(energy.mean(), 6), flush=True)
    write_csv(out/"points.csv", result)
    runs = total(result)+total(result, "from_f")
    write_csv(out/"totals.csv", runs)
    print(seed, "passes", sum(r["verified"] for r in result), runs, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    ap.add_argument("--reference", type=Path, help="Supply a prior deterministic contour to run CT-HYB")
    ap.add_argument("--intervals", type=int, default=32, choices=(4, 8, 16, 32))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--enforce", action="store_true")
    ap.add_argument("--seed", type=int, default=2520001)
    ap.add_argument("--steps", type=int, default=56)
    ap.add_argument("--mix", type=float, default=.4)
    ap.add_argument("--average", type=int, default=24)
    a = ap.parse_args()
    if not (1 <= a.average <= a.steps < 950 and 1 <= a.workers <= 8 and 0 < a.mix <= 1):
        ap.error("Check number of iterations and workers")
    if a.reference:
        measure(a.out, a.qmc, a.reference, a.seed, a.workers, a.enforce, a.steps, a.average, a.mix)
    else:
        reference(a.out, a.qmc, a.intervals)


if __name__ == "__main__":
    main()
