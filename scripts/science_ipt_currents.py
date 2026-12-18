"""Compare eigenstate traces of current squares and explicit Lehmann energies."""
import argparse
from pathlib import Path

from cascade_science.charge_current import compare
from science_ipt_chargetrace import CASES
from science_ipt_runs import json_dump, prepare
from science_ipt_weights import write_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    cases = list(CASES)
    cases.extend((beta, u, 0., 0., v) for u, beta in
                 ((0., 1.), (.1, .25), (58.16, 1.), (58.16, .1), (88., 1.9))
                 for v in (0., .1, 2., 6., 13., 25., 70.))
    cases = list(dict.fromkeys(cases))
    prepare(a.out, cases=cases, seed=None)
    rows = []
    for j, p in enumerate(cases):
        r = compare(*p)
        rows.append(dict(case=j, beta=p[0], u=p[1], mu=p[2], bath=p[3], v=p[4], **r))
        print(j, r["residual"], r["spectral"], r["ipt"], flush=True)
    exact = [r for r in rows if r["lower"] is not None]
    ipt = [r for r in exact if r["ipt"] is not None]
    summary = dict(cases=len(rows), exact=len(exact), ipt=len(ipt),
                   max_residual=max(abs(r["residual"]) for r in rows),
                   max_kernel=max(abs(r["kernel_error"]) for r in ipt),
                   min_exact=min(r["spectral"]-r["lower"] for r in exact),
                   ipt_negative=sum(1 for r in ipt if r["ipt"] < r["ipt_lower"]-1.e-7))
    write_csv(a.out/"currents.csv", rows)
    json_dump(a.out/"summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
