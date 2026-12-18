"""Independent rational check of the main certificate without NumPy, SciPy or LP software.

Run with the standard Python library only. Rebuild the set of possible paths
from the text tables and verify the model identities and the exact squared gaps.
"""
from argparse import ArgumentParser
from collections import defaultdict, Counter
import csv
from fractions import Fraction as Q
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import sys

TARGETS = dict(A="th1.02_xi10_eps6", B="th1.00_xi10_eps7", C="th1.00_xi10_eps10",
               D="th1.08_xi10_eps4", R="th1.06_xi10_eps6")
SCALES = [Q(1, 2), Q(3, 1000), Q(3, 1000)]
KEYS = ["mu_c", "nf", "midpoint"]
GRID = (27, 28, 29, 30, 31)


def require(value, message):
    if not value:
        raise ArithmeticError(message)


def data(path, hashes):
    raw = path.read_bytes()
    hashes[str(path)] = sha256(raw).hexdigest()
    return csv.DictReader(raw.decode("utf8").splitlines())


def controls(root, hashes):
    by = defaultdict(list)
    for r in data(root/"third_results/projections.csv", hashes):
        by[r["batch"], r["series"], r["nu"]].append(abs(float(r["dn_lattice"])))
    lower, upper, center = {}, {}, {}
    for r in data(root/"third_results/states.csv", hashes):
        code, series, start = r["code"], r["series"], r["start"]
        tag = (code, round(10*float(r["nu"])))
        require(r["verified"] == "True", "Unverified state")
        proj = by[series, code+"_"+start, r["nu"]]
        require(len(proj) == 3, "Missing projection")
        radius = .003+3*float(r["se_nf"])+max(proj)
        s = [float(r["projected"])]
        for side in [-1, 1]:
            s.append(float(r["lattice"])+side*float(r["variation"]))
            for k in ("midpoint", "lp", "long"):
                err = float(r["bound" if k == "midpoint" else "bound_"+k])
                s.append(float(r[k])+side*(err+3*float(r["se_"+k])))
        lo = [float(r["mu_c"])-.5, float(r["nf"])-radius, min(s)]
        hi = [float(r["mu_c"])+.5, float(r["nf"])+radius, max(s)]
        lower[tag] = list(map(min, lo, lower.get(tag, lo)))
        upper[tag] = list(map(max, hi, upper.get(tag, hi)))
        if (series, start) == ("third_ct", "low"):
            require(tag not in center, "Duplicate observation")
            center[tag] = [float(r[k]) for k in KEYS]
    require(len(center) == 25, "Incomplete targets")
    return lower, upper, center


def paths(root, hashes, moved):
    bank = {}
    for path in sorted((root/"nested").glob("th*/steps.csv")):
        name = path.parent.name
        labels = defaultdict(list)
        for row in data(path, hashes):
            if row["level"] != "1":
                continue
            require(row["model"] == name and row["freq"] == "1024" and row["length"] == "6",
                    "Unexpected model or mesh")
            k = round(10*float(row["nu"]))
            labels[k].append(tuple(map(float, (row[t] for t in KEYS))))
        for dx in ([0, -1, 1] if moved else [0]):
            for j, values in enumerate(product(*(labels[i+dx] for i in GRID))):
                bank[name, dx, j] = values
    return bank


def verify_dual(true, witnesses, lo, hi):
    """Rounded rational weights suffice. Compute directly at the worst endpoints."""
    count = [round(10000*float(t["probability"])) for t in witnesses]
    require(min(count) >= 0 and sum(count) > 0, "No valid support")
    weights = [Q(n, sum(count)) for n in count]
    result = []
    for k, scale in enumerate(SCALES):
        total = Q(0)
        for j in range(5):
            a = Q(true[j][k])
            b = [Q(t["values"][j][k]) for t in witnesses]

            def excess(z):
                return (a-z)**2-sum(w*(v-z)**2 for w, v in zip(weights, b, strict=True))

            total += min(excess(Q(lo[j][k])), excess(Q(hi[j][k])))
        result.append(total/(5*scale**2))
    require(min(result) > 0, "The rounded certificate does not give strict separation")
    return count, result


def recover(t, rivals):
    """Exhibit a true path beating every path from a different model."""
    probabilities = [Q(w) for w in t["weights"]]
    require(min(probabilities) >= 0 and sum(probabilities) > 0, "Invalid channel weight")
    proposal = [[Q(min(max(u, a), b)) for u, a, b in zip(x, lo, hi, strict=True)]
                for x, lo, hi in zip(t["trial"], t["lo"], t["hi"], strict=True)]

    def loss(path):
        return sum(w*((Q(p[k])-q[k])/SCALES[k])**2 for p, q in zip(path, proposal, strict=True)
                   for k, w in enumerate(probabilities))/(5*sum(probabilities))

    reserve = min(loss(path) for path in rivals)-loss(t["path"])
    require(reserve > 0, "Invalid primal witness")
    return reserve


def certify(root, source):
    hashes = {}
    low, high, centers = controls(root, hashes)
    banks = [paths(root, hashes, False), paths(root, hashes, True)]
    found = defaultdict(dict)
    hashes[str(source)] = sha256(source.read_bytes()).hexdigest()
    with gzip.open(source, "rt") as stream:
        for entry in map(json.loads, stream):
            if (entry["level"] != "axis1" or entry["affine"] or entry["broad"]
                    or entry["competitors"] != "all" or entry["scale"] not in [0., 1.]):
                continue
            code, shifted, scale = entry["code"], entry["shift"], entry["scale"]
            bank, name = banks[int(shifted)], TARGETS[code]
            shape = entry["target"]
            key = tuple(shape)
            tag = (code, shifted, scale)
            require(key not in found[tag] and shape[0] == name, "Duplicated or incorrect target")
            require([list(t) for t in bank[key]] == entry["path"], "Target path mismatch")
            for j, i in enumerate(GRID):
                middle = centers[code, i]
                for field, sample in [("lo", low), ("hi", high)]:
                    expected = [b+scale*(a-b) for a, b in zip(sample[code, i], middle, strict=True)]
                    require(expected == entry[field][j], "Box endpoint mismatch")
            if entry["status"] == "exclude":
                for t in entry["witness"]:
                    model = tuple(t["model"])
                    require(model[0] != name and [list(v) for v in bank[model]] == t["values"],
                            "Certificate includes a nonexistent rival or the target")
                weights, gaps = verify_dual(entry["path"], entry["witness"], entry["lo"], entry["hi"])
                proof = dict(counts=weights, gaps=[str(g) for g in gaps],
                             competitors=[u["model"] for u in entry["witness"]], minimum=float(min(gaps)))
            else:
                reserve = recover(entry, [p for idx, p in bank.items() if idx[0] != name])
                proof = dict(reserve=str(reserve), minimum=float(-reserve))
            found[tag][key] = dict(target=shape, **proof)
    report = []
    for code, moved, scale in product(TARGETS, [False, True], [0., 1.]):
        expected = {k for k in banks[int(moved)] if k[0] == TARGETS[code]}
        paths_found = found[code, moved, scale]
        require(bool(expected) and expected == paths_found.keys(), "Insufficient path coverage")
        best = min(r["minimum"] for r in paths_found.values())
        report.append(dict(code=code, moved=moved, scale=scale, best=best, excluded=best > 0.,
                           witnesses=list(paths_found.values())))
        print(code, moved, int(scale), len(paths_found), round(best, 6))
    return dict(hashes=hashes, paths=[len(b) for b in banks], groups=report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    result = certify(args.root, args.root/"metric_witness/proofs.jsonl.gz")
    result.update(script=sha256(Path(__file__).read_bytes()).hexdigest(), python=platform.python_version(),
                  args=sys.argv, seed=None)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
