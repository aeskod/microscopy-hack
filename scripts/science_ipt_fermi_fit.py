"""Can a positive mixture of Fermi functions reproduce one measured trace?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
import json
from pathlib import Path

from cascade_science.entropy_contrast import ExactLine
from cascade_science.fermi_mixture import Trace, propose
from science_ipt_entropy_data import FILES, HASH, PRIMARY, ROOT, series, windows
from science_ipt_runs import json_dump, prepare
from science_ipt_weights import write_csv

FIELDS = tuple(map(Q, ("0", "20.207", "25", "35", "50", "80")))
TOLS = tuple(map(Q, (".0001", ".001", ".01", ".05", ".2", "1", "5", "10", "20", "40", "80")))
DOMAINS = {"full": (38, 1), "step": (10, 1), "sparse": (38, 2)}


def branches(name):
    return ("e",) if name.startswith("zhang") else ("e", "h", "both")


def grid(line, branch, domain):
    n, h = DOMAINS[domain]
    nu = tuple(Q(k, 10) for k in range(-n if branch == "both" else 0, n+1, h))
    s = -1 if branch == "h" else 1
    return nu, tuple(s*line.relative(s*x) for x in nu)


def cases(root, fields, domains):
    pairs = windows(series(root))
    for name in PRIMARY:
        for idx, curve in enumerate(pairs[name]):
            line = ExactLine(curve)
            for branch in branches(name):
                for domain in domains:
                    nu, u = grid(line, branch, domain)
                    for field in fields:
                        for mass in (8, None):
                            key = dict(name=name, temperature=idx, T=curve.t, branch=branch,
                                       domain=domain, size=len(nu), L=str(field), mass=mass)
                            mu = tuple(a+field*x for a, x in zip(u, nu, strict=True))
                            yield key, Trace(line.t, nu, mu, mass)


def solve(case):
    key, trace = case
    steep = trace.steepness()
    lower, upper = None, None
    undecided = []
    for error in TOLS:
        if error < steep:
            continue
        # LP is only a proposal. If it cannot decide, refine the test grid.
        for spacing in (.18, .075, .035):
            w = propose(trace, error, spacing)
            if w:
                break
        if not w and trace.mass is None:
            # An eight-state primal also belongs to the larger class. The
            # converse implication (or copying a fixed-mass dual) is invalid.
            fixed = propose(Trace(trace.t, trace.nu, trace.mu, 8), error)
            if fixed and fixed["case"] == "primal":
                w = dict(**fixed, from_eight=True)
                spacing = .18
        if not w:
            undecided.append(str(error))
            continue
        w.update(error=str(error), spacing=spacing)
        if w["case"] == "primal":
            upper = w
            break
        lower = w
    return dict(key=key, monotone=str(steep), lower=lower, upper=upper, undecided=undecided)


def check(case, evidence):
    key, tr = case
    if key != evidence["key"] or str(tr.steepness()) != evidence["monotone"]:
        raise ValueError("Mismatched data or monotonicity bound")
    left, right = evidence["lower"], evidence["upper"]
    lower, upper = tr.steepness(), None
    if left:
        lb = Q(left["error"])
        if not tr.dual(lb, left["coefficients"]):
            raise ArithmeticError("Invalid separating witness")
        lower = max(lower, lb)
    if right:
        upper = Q(right["error"])
        if upper < lower or (left and upper == lower):
            raise ArithmeticError("Contradictory bounds")
        if not tr.primal(upper, list(map(Q, right["levels"])),
                         list(map(Q, right["weights"])), Q(right["offset"])):
            raise ArithmeticError("Invalid positive mixture")
    return dict(**key, monotone=float(tr.steepness()), lower=float(lower),
                upper=None if upper is None else float(upper),
                witnesses=0 if not left else sum(bool(c) for c in left["coefficients"]),
                levels=0 if not right else len(right["levels"]),
                undecided=" ".join(evidence["undecided"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--fields", type=Q, nargs="+", default=FIELDS)
    ap.add_argument("--domains", choices=DOMAINS, nargs="+", default=tuple(DOMAINS))
    ap.add_argument("--verify", type=Path)
    a = ap.parse_args()
    prepare(a.out, source=FILES, zhang_xlsx=HASH, root=str(a.root), fields=list(map(str, a.fields)),
            tolerances=list(map(str, TOLS)), domains=a.domains, seed=None, workers=a.workers)
    inputs = list(cases(a.root, a.fields, a.domains))
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        if a.verify:
            witnesses = json.loads((a.verify/"proofs.json").read_text())
        else:
            witnesses = []
            for result in pool.map(solve, inputs):
                witnesses.append(result)
                if len(witnesses) % 24 == 0:
                    print(len(witnesses), "/", len(inputs), result["key"], flush=True)
        if len(inputs) != len(witnesses):
            raise ValueError("Wrong number of certificates")
        rows = list(pool.map(check, inputs, witnesses))
    write_csv(a.out/"bounds.csv", rows)
    json_dump(a.out/"proofs.json", witnesses)
    print("verified", len(rows), "positive", sum(bool(r["levels"]) for r in rows),
          "separated", sum(bool(r["witnesses"]) for r in rows),
          "gaps", sum(bool(r["undecided"]) for r in rows))


if __name__ == "__main__":
    main()
