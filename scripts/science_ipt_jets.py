"""Certified center and directional coefficients for the coupled lattice proof."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as Q
import json
from pathlib import Path

from cascade_science.hexagon_bounds import plan, variance
from cascade_science.ipt_box import SCALE
from cascade_science.ipt_neighborhood import family
from cascade_science.lattice_jets import jets
from science_ipt_box import encode
from science_ipt_hexagon import arguments
from science_ipt_runs import ROOT, digest, json_dump, prepare


def pack(z):
    return encode(z.re)+encode(z.im)


def run_group(order, group):
    values = jets([args for j, args in group], order)
    return [dict(j=j, argument=[pack(a) for a in args], orders=list(order), value=[pack(z) for z in v])
            for (j, args), v in zip(group, values, strict=True)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--case", type=Path, default=ROOT/"examples/ipt_hexagon.json")
    ap.add_argument("--bath", type=Path, default=ROOT/"examples/ipt_neighborhood.json")
    a = ap.parse_args()
    if not 1 <= a.size <= 4096 or not 1 <= a.workers <= 16:
        ap.error("Invalid size or worker count")
    case, data = (json.loads(f.read_text()) for f in (a.case, a.bath))
    prepare(a.out, case=digest(a.case), bath=digest(a.bath), scale=SCALE, size=a.size,
            workers=a.workers, seed=None)
    family(data, 1)
    _, args, info = arguments(case, data, a.size, Q(".001"))
    cap = variance()
    if cap.b > 729*SCALE:
        raise ArithmeticError("Hybridization exceeds mass cap")
    json_dump(a.out/"static.json", dict(**info, variance=encode(cap)))
    groups = defaultdict(list)
    for j, arg in enumerate(args):
        groups[plan(*arg)[0]].append((j, arg))
    jobs = [(order, g[i:i+20]) for order, g in groups.items() for i in range(0, len(g), 20)]
    records = []
    with ProcessPoolExecutor(a.workers) as pool:
        futures = [pool.submit(run_group, order, g) for order, g in jobs]
        for future in as_completed(futures):
            result = future.result()
            start = min(r["j"] for r in result)
            records.extend(result)
            json_dump(a.out/f"group_{start:04d}.json", result)
            print(len(records), start, result[0]["orders"], flush=True)
    records.sort(key=lambda r: r["j"])
    if [r["j"] for r in records] != list(range(a.size)):
        raise ArithmeticError("Missing lattice data")
    json_dump(a.out/"jets.json", records)


if __name__ == "__main__":
    main()
