"""Cover complete parameter intervals in the symmetric neutral THF + IPT equation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np

from cascade_science.neutrality import I, SCALE, PARAMETERS, TOL, bath_bounds, certify, material
from science_ipt_ctcheck import read
from science_ipt_runs import KB, ROOT, data_path, digest, json_dump, prepare
from science_ipt_weights import write_csv


INPUT = ROOT/"examples/ipt_symmetry.csv"
GRID = 10**9


def up(v):
    return -((-v.b*GRID)//SCALE)


def down(v):
    return v.a*GRID//SCALE


def audit(rows, betas, us):
    """The exclusion itself needs only the 17 parameter vectors."""
    sources, coverage = {}, []
    for path in sorted((data_path()/"theory/ipt").glob("*.npz")):
        with np.load(path, allow_pickle=False) as f:
            temperature = float(f["T_K"])
            beta = Q(1/(KB*temperature))
            physical = 1/(Q(str(KB))*Q(str(temperature)))
            data = json.loads(str(f["params_json"]))["thf"]
            solver = str(f["solver"])
        pars = dict(zip(PARAMETERS, ("THETA", "GAMMA", "M", "VSTAR", "VSTARP", "LAM_AM"), strict=True))
        matches = [r for r in rows if all(abs(Q(data[v])-Q(r[k])) <= TOL for k, v in pars.items())]
        if (len(matches) != 1 or data.get("T0", 0) or "mean field lmf" not in solver
                or "no U2, t0=0" not in solver or not us[0] <= Q(data["U"]) <= us[-1]
                or not all(betas[0] <= b <= betas[1] for b in (beta, physical))):
            raise ValueError("Archive outside scope: "+path.name)
        sources[path.name] = digest(path)
        coverage.append(dict(model=path.stem, family=matches[0]["family"], u=data["U"],
                             beta=str(beta), beta_decimal=str(physical), sha256=sources[path.name]))
    if len(sources) != 86 or {v["family"] for v in coverage} != {v["family"] for v in rows}:
        raise ValueError("Incomplete parameter inventory")
    return sources, coverage


def block(job):
    row, length, request = job
    mat = material(row, length, request["parts"], request["bins"])
    beta = I.of(*request["beta"])
    gamma = I.of(request["gamma"])
    grid = bath_bounds(mat, beta, gamma, request["terms"])
    us = list(map(Q, request["u"]))
    pieces = []
    for lo, hi in zip(us, us[1:]):
        result = certify(mat, grid, I.of(lo, hi))
        pieces.append(dict(family=row["family"], length=length, u_min=str(lo), u_max=str(hi),
                           a_min=down(mat.mass), a_max=up(mat.mass), ell=up(grid.ell),
                           atomic=up(result["atomic"]), cap=up(result["cap"]), b=down(result["b"]),
                           moment=up(result["moment"]), gap=down(result["gap"])))
    return pieces


def inputs(a):
    rows = read(INPUT)
    if len(rows) != 17 or len({r["family"] for r in rows}) != len(rows):
        raise ValueError("Expected 17 families")
    us, beta = list(map(Q, a.u)), list(map(Q, a.beta))
    if (not 0 < beta[0] <= beta[1] or Q(a.gamma) < 0 or not 1 <= a.workers <= 12
            or len(us) < 2 or min(us) <= 0 or sorted(set(us)) != us
            or not all(0 <= n <= 48 for n in a.lengths) or len(set(a.lengths)) != len(a.lengths)
            or not 1 <= a.terms <= 4096 or not 1 <= a.bins <= 256):
        raise ValueError("Invalid comparison range")
    sources, archive = audit(rows, beta, us) if a.archive else ({}, [])
    request = dict(beta=a.beta, gamma=a.gamma, terms=a.terms, parts=a.parts,
                   bins=a.bins, u=a.u, lengths=a.lengths, tolerance=str(TOL),
                   table=digest(INPUT), scale=GRID)
    return rows, request, sources, archive


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--archive", action="store_true",
                    help="Check material and temperature metadata, and include the pinned sweep defaults")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--beta", nargs=2, default=[".998", "1.002"])
    ap.add_argument("--gamma", default="1")
    ap.add_argument("--terms", type=int, default=96)
    ap.add_argument("--parts", type=int, default=384)
    ap.add_argument("--bins", type=int, default=12)
    ap.add_argument("--u", nargs="+", default="30 31 32 35 40 45 50 55 60 70 80 90 100".split())
    ap.add_argument("--lengths", nargs="+", type=int, default=[6, 12, 24, 0])
    a = ap.parse_args()
    if a.archive and (6 not in a.lengths or Q(a.gamma) < 1):
        ap.error("Need L=6 and coverage of Gamma=1 for the pinned sweep recipe")
    rows, request, sources, archive = inputs(a)
    jobs = [(r, n, request) for r in rows for n in a.lengths]
    prepare(a.out, request=request, inputs=sources, seed=None, workers=a.workers)
    if archive:
        write_csv(a.out/"coverage.csv", archive)
    pieces, worst = [], []
    with ProcessPoolExecutor(a.workers) as pool:
        for group in pool.map(block, jobs):
            pieces.extend(group)
            bad = min(group, key=lambda r: r["gap"])
            worst.append(bad)
            print(bad["family"], bad["length"], bad["u_min"], bad["u_max"], bad["gap"], flush=True)
    write_csv(a.out/"proof.csv", pieces)
    write_csv(a.out/"worst.csv", worst)
    failures = [r for r in pieces if r["gap"] <= 0]
    summary = dict(rows=len(pieces), parameter_files=len(archive), incomplete=len(failures),
                   cells=len(jobs), minimum=min(r["gap"] for r in pieces),
                   by_mesh={n: min(r["gap"] for r in pieces if r["length"] == n) for n in a.lengths})
    json_dump(a.out/"summary.json", summary)
    print(summary, flush=True)
    if failures:
        raise SystemExit("Inconclusive. See proof.csv for the uncovered intervals.")


if __name__ == "__main__":
    main()
