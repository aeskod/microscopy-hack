"""Collect compact exact-arithmetic Matsubara witnesses. Replay needs only the CSV."""
import argparse
from collections import Counter
import csv
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from cascade_science.rational_bounds import certify, integers
from science_ipt_axis import CONTROL, SECOND
from science_ipt_enclosure import records
from science_ipt_runs import digest, prepare, json_dump
from science_ipt_weights import write_csv


def classify(row):
    fields = ("size", "occ", "tr", "ga", "sa", "gi", "si")
    args = {k: int(row[k]) for k in fields}
    return certify(args, *(F(row[k]) for k in ("beta", "u", "mu_f")))


def replay(path):
    result = Counter()
    with path.open() as f:
        for row in csv.DictReader(f):
            reason, gap = classify(row)
            expected = int(row["upper_e14"]) if row["upper_e14"] else None
            if reason != row["reason"] or gap != expected:
                raise ArithmeticError(f"Broken certificate for {row['model']} {row['nu']}")
            result[reason or "indeterminate"] += 1
    return result


def collect(source, qmc, length):
    for name, nu, beta, gamma, p, lat, row, vf, z, sigma, size in records(source, qmc):
        # Generous uniform upper bound for the official hexagon:
        # theta <= 1.2, k <= 2 * 1.703 * pi * theta / 360 < .036 inverse Angstrom,
        # V^2 <= gamma_fc^2 + (v' k)^2 < 44^2 + 72^2 < 10000.
        if (name == "rai" or abs(p.gamma) > 44 or abs(p.prime) > 2000 or
                not 0 < p.theta <= 1.2 or lat.variance > 10000):
            raise ValueError("Unverified hybridization bound")
        expected = 1j*(np.arange(size)+.5)*(2*np.pi/beta)
        if length > size or not np.array_equal(z, expected) or sigma.shape != z.shape:
            raise ValueError("Invalid Matsubara sequence")
        mf, mc = float(row["mu_f"]), float(row["mu_c"])
        hf, hc = p.w*(nu-vf), p.w*vf+p.v*(nu-vf)
        if abs(mf-(mc+hc-hf)) > 1e-10:
            raise ValueError("Inconsistent local potential")
        static = hc-hf-7*p.u*vf/8
        s, z = sigma[:length], z[:length]
        g = lat.green(z+static-s+mc, z+1j*gamma+mc)[0]
        if abs(g[0]-complex(float(row["gf0_re"]), float(row["gf0_im"]))) > 2e-12:
            raise ValueError("Inconsistent lattice state")
        entry = dict(series=source.name, model=name, nu=nu, beta=str(F(float(beta))),
                     u=str(F(float(p.u))), mu_f=str(F(mf)), **integers(g, s))
        reason, gap = classify(entry)
        yield dict(entry, reason=reason, upper_e14=gap)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path, help="New directory or, with --replay, a saved witness CSV")
    ap.add_argument("inputs", type=Path, nargs="*")
    ap.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    ap.add_argument("--length", type=int, default=256)
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    if a.replay:
        print(replay(a.out))
        return
    if not a.inputs or a.length < 1:
        ap.error("Provide at least one axis/atlas folder and a positive length")
    hashes = {str(src): {f.name: digest(f) for f in src.glob("*") if f.suffix in (".csv", ".json", ".npz")}
              for src in a.inputs}
    prepare(a.out, inputs=hashes, length=a.length, disks=["1e-6", "1e-2", "1e-2"], variance_upper=10000)
    table, summary = [], {}
    for source in a.inputs:
        rows = list(collect(source, a.qmc, a.length))
        bad = [r for r in rows if r["reason"]]
        summary[source.name] = dict(total=len(rows), rejected=len(bad),
                                    maps=len({r["model"] for r in bad}),
                                    control=sum(r["model"] == CONTROL for r in bad),
                                    second=sum(r["model"] == SECOND for r in bad),
                                    reasons=dict(Counter(r["reason"] for r in bad)),
                                    closest=max((r["upper_e14"] for r in bad if r["reason"]=="pair"),
                                                default=None))
        print(source, summary[source.name], flush=True)
        table.extend(rows)
    write_csv(a.out/"witnesses.csv", table)
    json_dump(a.out/"summary.json", summary)


if __name__ == "__main__":
    main()
