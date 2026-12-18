"""Rigorous reference tables for a sign change at the 5/6 charge facet."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as Q
import json
from pathlib import Path

from cascade_science.hexagon_bounds import PI, plan
from cascade_science.ipt_box import C, I, SCALE, ZERO
from cascade_science.ipt_neighborhood import rational_center
from cascade_science.mesh_bounds import invariants
from science_ipt_box import encode
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_tables import integrate_group, pairs, thermal_group


def reference(case, size):
    grid, tag = case["grid"], case["constraint"]
    nu, gamma, eta, beta, u = (Q(case[s]) for s in ("nu", "damping", "eta", "beta", "u"))
    if (beta != Q(4505353749043757, 4503599627370496) or grid not in (0, 6, 12)
            or type(grid) is not int or gamma != 1 or u != Q("58.16") or nu != Q("1.8")
            or not (tag == "lo" and eta == 0 or tag == "hi" and eta == Q(1, 4)
                    or tag == "root" and 0 < eta < Q(1, 4))):
        raise ValueError("Unsupported material or constraint")
    vf, mc = Q(case["vf"]), Q(case["mu_c"])
    mf = mc+Q("47.955")*vf+(Q("49.25344797926163")-Q("47.955"))*(nu-vf)
    h = I.of(mf-7*u*vf/8)
    sigma = rational_center(I.of(beta), pairs(case["self_energy"], 1400), size)
    args = []
    for j, item in enumerate(sigma):
        z = C(ZERO, (2*j+1)*PI/I.of(beta))
        args.append((z+h-item, z+C(I.of(mc), I.of(gamma))))
    return args, invariants(grid), pairs(case["bath"], 729)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("case", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--size", type=int, default=1536)
    ap.add_argument("--low", type=int, default=96)
    ap.add_argument("--thermal", type=int, default=16384)
    a = ap.parse_args()
    if (not 1024 <= a.size <= 4096 or not 1 <= a.workers <= 12 or
            not 1 <= a.low <= a.size or not a.size < a.thermal <= 65536):
        ap.error("Invalid sizes or worker count")
    case = json.loads(a.case.read_text())
    args, (mass, mean), lines = reference(case, a.size)
    prepare(a.out, case=digest(a.case), scale=SCALE, size=a.size, low=a.low,
            thermal=a.thermal, workers=a.workers, seed=None)
    json_dump(a.out/"control.json", case)
    json_dump(a.out/"static.json", dict(mass=encode(mass), k2=encode(mean)))
    buckets = defaultdict(list)
    grid = case["grid"]
    for j, arg in enumerate(args):
        buckets[None if grid else plan(*arg)[0]].append((j, arg))
    jobs = [(k, vals[i:i+24]) for k, vals in buckets.items() for i in range(0, len(vals), 24)]
    records = []
    with ProcessPoolExecutor(a.workers) as pool:
        thermal = pool.submit(thermal_group, case, lines, a.size, a.low, a.thermal)
        pending = [pool.submit(integrate_group, grid, k, d) for k, d in jobs]
        for fut in as_completed(pending):
            records.extend(fut.result())
            print(len(records), a.size, flush=True)
        json_dump(a.out/"coefficients.json", thermal.result())
    records.sort(key=lambda r: r["j"])
    if [v["j"] for v in records] != list(range(a.size)):
        raise ValueError("Missing grid points")
    json_dump(a.out/"jets.json", records)


if __name__ == "__main__":
    main()
