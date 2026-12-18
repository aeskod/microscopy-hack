"""Single-prefix consistency of different source grids with replayable necessary conditions."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
import json
from pathlib import Path

from cascade_science.charge_moments import Incompatible, certify
from cascade_science.current_limits import best_residual, reverse_pivots, upper_second
from cascade_science.current_projection import estimate, form, gap, positive, setup
from science_ipt_ctcheck import read
from science_ipt_moments import ID, Q12, lower
from science_ipt_projection import TESTS, identifier
from science_ipt_runs import CONTROL, digest, json_dump, prepare
from science_ipt_weights import write_csv

RADII = {k: list(TESTS[k]) for k in ("calibrated", "coarser", "wide")}
RADII.update(double=["1e-8", ".0002", ".01"], tenfold=["1e-7", ".001", ".01"])


def decide(w, rule, record=None):
    target = dict(**{k: w[k] for k in ID}, rule=rule, size=w["data"]["size"])
    radii = RADII[rule]

    def row(method, value=None, marker="", ok=True):
        return dict(**target, method=method, value=value, witness=marker, excluded=ok)

    try:
        r = certify(w["data"], w["beta"], w["u"], *radii[:2], mu_f=w["mf"], emu=radii[2],
                    variance=w["cap"])
        value, label = min((v.b, k) for k, v in r.items() if k.startswith(("P", "H")))
        if value < 0:
            return row("facet", lower(-value), label)
        diff = r["difference"]
        if diff.a > 0 or diff.b < 0:
            return row("first", lower(max(diff.a, -diff.b)), "+" if diff.a > 0 else "-")
        p = setup(w, radii)
        for chain in (False, True):
            cap = upper_second(p, r["skew"], chain=chain)
            value, idx = best_residual(p, cap, r["required"])
            if value > 0:
                return row("chain" if chain else "second", lower(value), ",".join(map(str, idx)))
    except Incompatible as exc:
        return row("interval", marker=str(exc))

    if record is None:
        best = None
        for alpha, i, steps in [(8, 1, 160), (1, 1, 100), (4, 2, 140), (8, 0, 170),
                                (6, 1, 300), (8, 1, 300), (1, 2, 160)]:
            if i >= len(p.data):
                continue
            vector = estimate(p, i, iterations=steps, alpha=alpha)
            diag, off, _ = form(p, i, vector, alpha=alpha)
            score = gap(diag, off)
            if best is None or score > best[0]:
                best = score, alpha, i, vector
            if score > 0:
                break
        _, alpha, idx, trial = best
    else:
        if record["method"] != "current":
            raise ValueError("Missing trial direction")
        alpha, idx, trial = json.loads(record["witness"])
    diag, off, _ = form(p, idx, trial, alpha=alpha)
    lo = gap(diag, off)
    if lo > 0:
        # Strict Sylvester and independent rational verification, in opposite orders.
        shift = max(Q(0), Q(lower(lo), Q12)-Q(1, 10**6))
        pivots = reverse_pivots(p, idx, trial, shift, alpha=alpha)
        if not positive(diag, off) or len(pivots) != 9 or min(pivots) <= 0:
            raise ArithmeticError("Projection failed independent rational arithmetic")
    marker = json.dumps([alpha, idx, trial], separators=(",", ":"))
    return row("current", lower(lo), marker, lo > 0)


def process(job):
    name, source, original, out, cfg, replay = job
    path = out/name/"proof.csv"
    if replay:
        saved = read(path)
    else:
        path.parent.mkdir()
    data = []

    def lines(folder):
        with (folder/name/"statistics.jsonl").open() as s:
            for line in s:
                yield json.loads(line)
    seen = set()
    for w, main in zip(lines(source), lines(original), strict=True):
        if w["data"]["size"] == 256:
            if w != main:
                raise ArithmeticError("Changed first 256 input centers")
            continue
        if (w["data"]["size"] != 512 or main["data"]["size"] < 512 or w["model"] != name
                or any(main[k] != w[k] for k in (*ID, "cap", "u", "mf", "beta"))):
            raise ValueError("Inconsistent inputs")
        offset = {512: 0, 1024: 1, 2048: 2}[main["data"]["size"]]
        tail = main["data"]["endpoints"][offset:]
        if (w["data"]["endpoints"][:len(tail)] != tail or (not offset and w["data"] != main["data"])):
            raise ArithmeticError("Changed prefix frequency")
        if w["level"] not in cfg["levels"]:
            continue
        if identifier(w) in seen:
            raise ValueError("Duplicate state")
        seen.add(identifier(w))
        for rule in cfg["tests"]:
            data.append(decide(w, rule, saved[len(data)] if replay else None))
    if not data:
        raise ValueError("Missing selected models")
    if replay:
        if [{k: "" if v is None else str(v) for k, v in r.items()} for r in data] != saved:
            raise ArithmeticError(f"Different decisions on {name}")
    else:
        write_csv(path, data)
    return name, len(data), sum(not r["excluded"] for r in data)


def summarize(out, cfg, replay):
    groups, missed = defaultdict(list), []
    for name in cfg["models"]:
        for r in read(out/name/"proof.csv"):
            groups[int(r["level"]), r["rule"]].append(r)
    if set(groups) != {(level, rule) for level in cfg["levels"] for rule in cfg["tests"]}:
        raise ValueError("Some settings not tested")
    results = []
    for (level, rule), sample in sorted(groups.items()):
        keys = defaultdict(list)
        count = Counter()
        gaps = defaultdict(list)
        for r in sample:
            passed = r["excluded"] == "True"
            keys[identifier(r)[:2]].append(passed)
            if passed:
                count[r["method"]] += 1
                if r["value"]:
                    gaps[r["method"]].append(int(r["value"]))
            else:
                missed.append(r)
        if len({key[0] for key in keys}) != len(cfg["models"]):
            raise ValueError("Incomplete group")
        values = {k: count[k] for k in ("interval", "facet", "first", "second", "chain", "current")}
        bounds = {k+"_min": min(gaps[k], default=None) for k in values if k != "interval"}
        results.append(dict(level=level, rule=rule, states=len(sample), keys=len(keys),
                            excluded=sum(count.values()), all_excluded=sum(map(all, keys.values())),
                            **values, **bounds))
    answer = dict(total=sum(len(x) for x in groups.values()), unresolved=len(missed),
                  scale=Q12, results=results)
    if replay:
        if answer != json.loads((out/"summary.json").read_text()):
            raise ArithmeticError("Changed aggregate")
    else:
        json_dump(out/"summary.json", answer)
        write_csv(out/"counts.csv", results)
        if missed:
            write_csv(out/"unresolved.csv", missed)
    print(answer["total"], answer["unresolved"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", type=Path, default=Path("outputs/prefix512"))
    ap.add_argument("--original", type=Path, default=Path("outputs/moments"))
    ap.add_argument("--tests", nargs="+", default=["coarser"], choices=RADII)
    ap.add_argument("--levels", type=int, nargs="+", default=list(range(6)))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    prefix, original = [json.loads((p/"run.json").read_text())["settings"]
                        for p in (args.source, args.original)]
    if (prefix["fixed_size"] != 512 or prefix["inputs"] != original["inputs"]
            or original.get("fixed_size") is not None or prefix["models"] != original["models"]):
        raise ValueError("Inconsistent source manifests")
    if args.replay:
        cfg = json.loads((args.out/"run.json").read_text())["settings"]
        if cfg["radii"] != RADII:
            raise ValueError("Changed uncertainty disks")
    else:
        names = args.models or sorted(prefix["models"], key=lambda k: (k != CONTROL, k))
        if (not set(names) <= set(prefix["models"]) or len(set(names)) != len(names)
                or not set(args.levels) <= set(range(6)) or len(set(args.levels)) != len(args.levels)
                or len(set(args.tests)) != len(args.tests)):
            raise ValueError("Invalid model or level selection")
        cfg = dict(models=names, tests=args.tests, levels=args.levels, radii=RADII, workers=args.workers, seed=None)
    if not 1 <= args.workers <= 12:
        ap.error("Choose 1 to 12 workers")
    hashes = {f"{tag}/{name}": digest(folder/name/"statistics.jsonl")
              for name in cfg["models"] for tag, folder in (("prefix", args.source), ("base", args.original))}
    if args.replay:
        if cfg["inputs"] != hashes:
            raise ArithmeticError("Different source statistics")
    else:
        prepare(args.out, inputs=hashes, **cfg)
    jobs = [(name, args.source, args.original, args.out, cfg, args.replay) for name in cfg["models"]]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(process, jobs):
            print(*result, flush=True)
    summarize(args.out, cfg, args.replay)


if __name__ == "__main__":
    main()
