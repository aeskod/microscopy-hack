"""Generate exact interval tables for the L=6, L=12 or continuous-zone controls."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as Q
import json
from pathlib import Path

from cascade_science.hexagon_bounds import PI, plan
from cascade_science.ipt_box import C, I, SCALE, ZERO
from cascade_science.ipt_neighborhood import rational_center
from cascade_science.mesh_bounds import integrate_mesh, invariants
from cascade_science.thermal_jets import center
from science_ipt_box import encode
from science_ipt_jets import pack, run_group
from science_ipt_runs import digest, json_dump, prepare


def pairs(records, cap):
    lines = [(Q(e), Q(w)) for e, w in records]
    if not lines or any(w <= 0 for e, w in lines) or sum(w for e, w in lines) > cap:
        raise ArithmeticError("Invalid rational input measure")
    return lines


def reference(case, size):
    gamma, grid = Q(case["damping"]), case["grid"]
    beta = I.of(case["beta"])
    if (Q(case["beta"]) != Q(4505353749043757, 4503599627370496) or grid not in (0, 6, 12)
            or type(grid) is not int or not 0 <= gamma <= 1 or Q(case["u"]) != Q("58.16")
            or Q(case["nu"]) != 2):
        raise ValueError("Unsupported material")
    vf, mc = Q(case["vf"]), Q(case["mu_c"])
    mf = mc+Q("47.955")*vf+Q("49.25344797926163")*(2-vf)-Q("47.955")*(2-vf)
    h = I.of(mf-7*Q("58.16")*vf/8)
    sigma = rational_center(beta, pairs(case["self_energy"], 1000), size)
    args = []
    for j, item in enumerate(sigma):
        z = C(ZERO, (2*j+1)*PI/beta)
        args.append((z+h-item, z+C(I.of(mc), I.of(gamma))))
    return args, invariants(grid), pairs(case["bath"], 729)


def integrate_group(grid, order, data):
    if not grid:
        return run_group(order, data)
    return [dict(j=j, argument=list(map(pack, args)), orders=[grid],
                 value=list(map(pack, integrate_mesh(*args, grid)))) for j, args in data]


def thermal_group(case, bath, size, low, thermal):
    beta = I.of(case["beta"])
    delta = rational_center(beta, bath, thermal)
    t = center(beta, I.of(case["m"]), delta, size, low)
    diag = t.pop("diagnostics")
    return dict(delta=list(map(pack, delta[:size])), diagnostics={k: encode(v) for k, v in diag.items()},
                **{k: list(map(pack, values[:size] if k == "weiss" else values)) for k, values in t.items()})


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
