"""Propose rational reference functions for four lattice and damping controls.

Only an initial guess. All acceptance tests of existence are separate.
"""
import argparse
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from cascade_science.bath import hybridization
from cascade_science.radial import Hexagon
from cascade_science.spline_integral import SplineGrid
from cascade_science.thf_reference import Lattice, Model, Problem, State
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_nested import BETA
from science_ipt_runs import CONTROL, digest, json_dump, prepare


def proposal(z, values, mass, span, step):
    far = np.geomspace(span, 1.e5, 150)
    poles = np.r_[-far[::-1], np.arange(-span+step, span, step), far]
    y = 1/(z[:, None]-poles)
    a = np.vstack((y.real, y.imag, np.ones(len(poles))*.01))
    b = np.r_[values.real, values.imag, .01*mass]
    x, _ = nnls(a, b)
    lines = [[str(float(t)), str(float(w))] for t, w in zip(poles, x, strict=True) if w > 0]
    return lines, dict(fit=float(max(abs(y@x-values))), mass=float(x.sum()), mass_difference=float(x.sum()-mass),
                       m1=float(poles@x), m2=float(poles**2@x), count=len(lines))


def generate(grid, damping, p, folder):
    num = 1024
    level = {6: 1, 12: 2, 0: 3}[grid]
    record, = [r for r in read(folder/"steps.csv") if float(r["nu"]) == 2 and int(r["level"]) == level]
    with np.load(folder/"states.npz") as z:
        state = State(2-float(record["shift"])/p.w, float(record["mu_c"]), float(record["mt"]),
                      z[str(level)][int(record["index"])])
    lattice = Lattice.build(p, grid) if grid else Hexagon(p, 320)
    q = Problem(p, lattice, BETA, num, float(damping))
    q.grid = SplineGrid(BETA, num)
    state, r, _ = q.solve(2., state, mix=.22, maxit=320, tol=1.e-9)
    if not r["converged"] or max(r["ds"], 40*r["dvf"], r["charge_error"]) > 1.e-8:
        raise ArithmeticError("Numerical proposal failed")
    h = r["mu_f"]-7*p.u*state.vf/8
    d = hybridization(lattice, q.grid.z, r["mu_c"], float(damping), h, state.sigma)[0]
    sd, ds = proposal(q.grid.z, d, lattice.variance, 250., .5)
    ss, ssdiag = proposal(q.grid.z, state.sigma, r["moment"], 350., .2)
    case = dict(grid=grid, damping=str(damping), nu="2", beta=str(Q(float(BETA))), u="58.16",
                vf=str(float(state.vf)), mu_c=str(r["mu_c"]), m=str(r["mt"]), strength=str(r["moment"]),
                bath=sd, self_energy=ss)
    return case, dict(n=r["nf"], margin=r["margin"], mu_c=r["mu_c"], h=h, m=r["mt"], ds=r["ds"],
                      bath=ds, self_energy=ssdiag)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--grids", type=int, nargs="+", default=[6, 0, 12], choices=(6, 0, 12))
    ap.add_argument("--damping", type=Q, nargs="+", default=[Q(1), Q(0)])
    a = ap.parse_args()
    folder = a.root/"nested"/CONTROL
    p, _, hashes = configuration(CONTROL, 6, a.root/"qmc")
    if p != Model(58.16, 47.955, 49.25344797926163, 1.06, -26.184, 2.528, -4335., 1633., .339):
        raise ArithmeticError("Unexpected material")
    if any(x not in (0, 1) for x in a.damping):
        ap.error("Use 0 or 1 meV")
    for name in ["steps.csv", "states.npz"]:
        hashes[str(folder/name)] = digest(folder/name)
    prepare(a.out, seed=None, source=hashes, damping=list(map(str, a.damping)), grids=a.grids)
    for l in a.grids:
        for gamma in a.damping:
            case, details = generate(l, gamma, p, folder)
            key = f"L{l}_G{gamma}"
            json_dump(a.out/f"{key}.json", case)
            json_dump(a.out/f"{key}_diagnostics.json", details)
            print(key, details, flush=True)


if __name__ == "__main__":
    main()
