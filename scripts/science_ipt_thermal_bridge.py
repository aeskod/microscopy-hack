"""Separation of two measured temperature curves by a common-DOS test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from fractions import Fraction as Q
import json
from pathlib import Path

from cascade_science.entropy_contrast import ExactLine
from cascade_science.thermal_bridge import Box, Samples, suggest, verify
from science_ipt_entropy_data import FILES, HASH, PRIMARY, ROOT, series, windows
from science_ipt_fermi_fit import branches
from science_ipt_runs import json_dump, prepare
from science_ipt_weights import write_csv


ERRORS = tuple(map(Q, ("0", ".01", ".05", ".1", ".2", ".5", "1", "2", "5")))
FINE = tuple(sorted(set(ERRORS+tuple(Q(i, 20) for i in range(1, 101)))))
FIELDS = {"nominal": ("20.207", "20.207"), "area": ("20.20", "20.22"),
          "local": ("20", "25"), "wide": ("0", "80")}
DOMAINS = {"regular": ("0", "3.8"), "native": ("0", "3.8"), "raw": ("0", "3.8"),
           "inner": (".2", "3.5"), "middle": (".5", "3.2"), "first": (".1", ".9")}


def sample(line, branch, domain):
    a, b = map(Q, DOMAINS[domain])
    s = -1 if branch == "h" else 1
    lo = -b if branch == "both" else a
    if domain == "regular":
        x = tuple(Q(k, 10) for k in range(int(10*lo), int(10*b)+1))
    else:
        src = {s*v for v in line.x if lo <= s*v <= b}
        if domain == "native":
            src.update((lo, b))
        x = tuple(sorted(src))
    return Samples(line.t, x, tuple(s*line.relative(s*v) for v in x))


def decreasing(data, slope):
    i, best, pair = 0, Q(0), None
    z = [u+slope*x for u, x in zip(data.u, data.x, strict=True)]
    for j in range(1, len(z)):
        if z[i]-z[j] > best:
            best, pair = z[i]-z[j], [i, j]
        if z[j] > z[i]:
            i = j
    return best, pair


def direct(cold, hot, box):
    """Low slopes can be excluded by strict increase alone."""
    for which, s, l in (("cold", cold, box.right),
                        ("hot", hot, box.right*(1+box.stretch)+box.hhi)):
        gap, pair = decreasing(s, l)
        if gap > 2*box.error:
            return dict(monotone=which, pair=pair)
    return suggest(cold, hot, box)


def check_piece(cold, hot, box, cert):
    if "monotone" in cert:
        if cert["monotone"] not in ("cold", "hot"):
            raise ValueError("Unknown trace")
        s, l = ((cold, box.right) if cert["monotone"] == "cold" else
                (hot, box.right*(1+box.stretch)+box.hhi))
        i, j = cert["pair"]
        if not 0 <= i < j < len(s.x):
            raise ValueError("Unordered pair")
        v = s.u[i]-s.u[j]-l*(s.x[j]-s.x[i])-2*box.error
        if v <= 0:
            raise ArithmeticError("No strict descent certified")
        return dict(descending=str(v))
    left, right = verify(cold, hot, box, cert)
    return dict(up_margin=str(left), down_margin=str(right), nu_up=str(hot.x[cert["up"]]),
                nu_down=str(hot.x[-1-cert["down"]]))


def search(cold, hot, box, depth=8):
    """Bisection in L, with early failure if even a point is undecided."""
    stack, proofs = [(box.left, box.right, 0)], []
    while stack:
        a, b, k = stack.pop()
        part = replace(box, left=a, right=b)
        w = direct(cold, hot, part)
        if w is not None:
            proofs.append(dict(left=str(a), right=str(b), claim=w))
            continue
        if k == depth or a == b or len(proofs) >= 100:
            return None
        mid = (a+b)/2
        if k == 0 and any(direct(cold, hot, replace(part, left=L, right=L)) is None
                          for L in (a, mid, b)):
            return None
        stack.extend(((mid, b, k+1), (a, mid, k+1)))
    return proofs


def confirm(cold, hot, box, proofs):
    if not proofs:
        raise ValueError("Missing field partition")
    edge, complete = box.left, []
    for p in proofs:
        a, b = Q(p["left"]), Q(p["right"])
        if a != edge or b < a or b > box.right:
            raise ValueError("Gap or overlap in field partition")
        checks = check_piece(cold, hot, replace(box, left=a, right=b), p["claim"])
        complete.append(dict(left=p["left"], right=p["right"], claim=p["claim"], **checks))
        edge = b
    if edge != box.right:
        raise ValueError("Incomplete partition")
    return complete


def problem(cold, hot, name, branch, domain, field, mass=None, calibration="0", slope="0", fine=False):
    l, r = map(Q, FIELDS[field])
    drift, bias = Q(calibration), Q(slope)
    initial = Box(l, r, Q(0), mass, drift, drift, -bias, bias)
    key = dict(name=name, branch=branch, domain=domain, field=field, mass=mass, calibration=calibration,
               slope=slope, fine=fine, t0=str(cold.t), t1=str(hot.t), n0=len(cold.x), n1=len(hot.x))
    return key, cold, hot, initial


def jobs(root, group):
    pairs = windows(series(root))
    for name in PRIMARY:
        c, h = map(ExactLine, pairs[name])
        for branch in branches(name):
            for domain in DOMAINS:
                if domain not in {
                        "main": ("native", "regular"), "mass": ("native", "regular"),
                        "interior": ("raw", "inner", "middle", "first"),
                        "calibration": ("native",), "tight": ("native", "regular")}[group]:
                    continue
                args = sample(c, branch, domain), sample(h, branch, domain), name, branch, domain
                if group == "main":
                    for field in FIELDS:
                        yield problem(*args, field)
                if group == "mass":
                    for field in ("nominal", "wide"):
                        for m in (8, 24):
                            yield problem(*args, field, mass=m)
                if group == "interior":
                    for field in ("nominal", "wide"):
                        yield problem(*args, field)
                if group == "tight":
                    yield problem(*args, "nominal", fine=True)
                if group == "calibration":
                    for field in ("area", "wide"):
                        for d in (".005", ".01", ".02", ".05"):
                            yield problem(*args, field, calibration=d)
                        for d in (".25", ".5", "1", "2"):
                            yield problem(*args, field, slope=d)


def solve(task):
    key, cold, hot, initial = task
    errors = FINE if key["fine"] else ERRORS
    lo, hi = -1, len(errors)
    final, proof = None, None
    while hi-lo > 1:
        k = (lo+hi)//2
        box = replace(initial, error=errors[k])
        cert = search(cold, hot, box)
        if cert:
            try:
                proof = confirm(cold, hot, box, cert)
            except ArithmeticError:
                # Floating-point search is only a proposal.
                hi = k
                continue
            final = str(errors[k])
            lo = k
        else:
            hi = k
    return dict(key=key, lower=final, pieces=proof)


def check(task, evidence):
    key, cold, hot, initial = task
    if key != evidence["key"]:
        raise ValueError("Data or experimental setup changed")
    e = evidence["lower"]
    parts = evidence["pieces"]
    slopes = 0
    if e is not None:
        box = replace(initial, error=Q(e))
        if confirm(cold, hot, box, parts) != parts:
            raise ValueError("Mismatch in recomputed exact margins")
        slopes = sum("descending" in p for p in parts)
    elif parts is not None:
        raise ValueError("Malformed negative result")
    return dict(**key, excluded=e is not None, error=None if e is None else float(Q(e)),
                intervals=len(parts or []), monotone=slopes)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--group", choices=("main", "mass", "tight", "interior", "calibration"),
                    default="main")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--verify", type=Path)
    a = ap.parse_args()
    prepare(a.out, source=FILES, zhang_xlsx=HASH, root=str(a.root), fields=FIELDS, windows=DOMAINS,
            tolerances=list(map(str, FINE if a.group == "tight" else ERRORS)), group=a.group,
            seed=None, workers=a.workers)
    cases = list(jobs(a.root, a.group))
    with ProcessPoolExecutor(a.workers) as pool:
        if a.verify:
            proofs = json.loads((a.verify/"proofs.json").read_text())
        else:
            proofs = []
            for ev in pool.map(solve, cases):
                proofs.append(ev)
                k = ev["key"]
                print(len(proofs), len(cases), *(k[x] for x in ("name", "branch", "domain", "field",
                                                               "mass", "calibration", "slope")),
                      ev["lower"], len(ev["pieces"] or []), flush=True)
        if len(cases) != len(proofs):
            raise ValueError("Wrong number of results")
        rows = list(pool.map(check, cases, proofs))
    write_csv(a.out/"bounds.csv", rows)
    json_dump(a.out/"proofs.json", proofs)
    print("verified", sum(int(r["excluded"]) for r in rows), "/", len(rows),
          "pieces", sum(r["intervals"] for r in rows))


if __name__ == "__main__":
    main()
