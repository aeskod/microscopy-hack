"""Rule out any physically admissible IPT root on an entire unbounded domain."""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

from cascade_science.ipt_box import I, SCALE, example
from cascade_science.ipt_exclusion import exclusion
from science_ipt_box import controls, encode
from science_ipt_runs import json_dump, prepare
from science_ipt_weights import write_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--mass-depth", type=int, default=5)
    ap.add_argument("--only", choices=["near", "rounded"])
    ap.add_argument("--family", action="store_true", help="Cover all common atom offsets in [0,16] meV")
    a = ap.parse_args()
    cases = [r for r in controls() if not a.only or r["k"] == a.only]
    if a.family:
        cases = [dict(r, shift=["0", "16"], convention="family") for r in cases if r["convention"] == "bare"]
    cases = [{k: v for k, v in r.items() if k not in ("mt", "x", "dm", "dx", "root")} for r in cases]
    prepare(a.out, scale=SCALE, seed=None, count=a.count, depth=a.depth, mass_depth=a.mass_depth,
            controls=cases)
    rows, unresolved = [], 0
    for case in cases:
        key, conv = case["k"], case["convention"]
        d, _, _ = example(local=conv == "local", simple=key == "rounded")
        if a.family:
            d = replace(d, shift=I.of(*case["shift"]))
        domain, result, ok = exclusion(d, a.count, a.depth, a.mass_depth)
        leaves = []
        for r in result:
            item = dict(mt=encode(r["mt"]), n=encode(r["n"]), depth=r["depth"], reason=r["reason"])
            item["cells"] = [[x, y, method, encode(bound)] for x, y, method, bound in r["cells"]]
            leaves.append(item)
        json_dump(a.out/f"{key}_{conv}.json",
                  dict(scale=SCALE, domain={k: encode(v) for k, v in domain.items()}, leaves=leaves))
        methods = Counter(c[2] for r in result for c in r["cells"])
        reasons = Counter(r["reason"] for r in result)
        # Lower bound on the smallest residual (per cell, in its excluding equation).
        min_gap = min((max(-v.b, v.a) for r in result for _, _, _, v in r["cells"]), default=0)
        record = dict(case=key, convention=conv, excluded=ok, count=a.count,
                      slabs=len(result), max_depth=max(r["depth"] for r in result),
                      outside=reasons["outside"], unresolved=reasons["undecided"],
                      cells=sum(methods.values()), charge=methods["charge"],
                      mass_upper=methods["mass_upper"], mass_lower=methods["mass_lower"],
                      min_gap_q14=(10**14*min_gap)//SCALE)
        rows.append(record)
        unresolved += record["unresolved"]
        print(record, flush=True)
    write_csv(a.out/"summary.csv", rows)
    if unresolved:
        raise SystemExit(f"Domain not covered. Unresolved slabs: {unresolved}")


if __name__ == "__main__":
    main()
