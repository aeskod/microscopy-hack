"""Nine sign intervals for interacting DMFT, and an illustrative decoupled limit."""
import argparse
from fractions import Fraction as Q
from math import comb, floor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from cascade_science.exact_faces import (BAND, BETA, DAMPING, FEEDBACK, HEIGHT, LINK, SLOPE,
                                         U, V, W, certificate)
from science_ipt_runs import json_dump, prepare
from science_ipt_weights import write_csv


def decoupled(x):
    b, u, a = map(float, (BETA, U, FEEDBACK))
    t = -2*np.arctanh(x/8)
    mf = t/b+a*x
    j = np.arange(-4, 5)
    logs = np.log([comb(8, q+4) for q in j])+b*j*(mf-u*j/2)
    z = logsumexp(logs)
    weight = np.exp(logs-z)
    avg = weight@j
    chi = b*(weight@(j-avg)**2)
    value = mf*x-z/b-t*x/b-16*np.log(2*np.cosh(t/2))/b-a*x*x/2
    curvature = 1/chi+1/(4*b*(1-(x/8)**2))-a
    return dict(x=x, mu_f=mf, mu_c=t/b, residual=avg-x, chi_atom=chi, F=value,
                curvature=curvature)


def run(out, parts):
    settings = dict(beta=BETA, interaction=U, W=W, V=V, height=HEIGHT, slope=SLOPE, link=LINK,
                    band=BAND, damping=DAMPING, nu=Q(0))
    prepare(out, settings={k: str(v) for k, v in settings.items()}, seed=None, parts=parts,
            units="meV", scope="weak-coupling counterexample, not the physical control lattice")
    f, c, err_f, err_c = certificate(parts)
    rows = [dict(coord=name, at=str(x), sign=s, before_q12=floor(10**12*m), lower_q12=floor(10**12*t))
            for name, group in [("x", f), ("r", c)] for x, s, m, t in group]
    write_csv(out/"faces.csv", rows)
    data = dict(loss_f=str(err_f), loss_c=str(err_c), boxes=len(f)-1,
                min_f_q12=min(r["lower_q12"] for r in rows if r["coord"] == "x"),
                min_c_q12=min(r["lower_q12"] for r in rows if r["coord"] == "r"))
    json_dump(out/"certified.json", data)
    print(data, flush=True)
    values = []
    for i in range(len(f)-1):
        left, right = float(f[i][0]), float(f[i+1][0])
        root = brentq(lambda x: decoupled(x)["residual"], left, right, xtol=1.e-15)
        result = decoupled(root)
        if abs(result["residual"]) > 1.e-10:
            raise ArithmeticError("Decoupled-limit root was not resolved")
        values.append(dict(i=i, **result, dF=result["F"]-decoupled(0.)["F"]))
    write_csv(out/"decoupled.csv", values)
    print("limit", [round(v["x"], 8) for v in values], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--parts", type=int, default=1024)
    args = ap.parse_args()
    if not 16 <= args.parts <= 65536:
        ap.error("Expected 16 to 65536 partitions")
    run(args.out, args.parts)
