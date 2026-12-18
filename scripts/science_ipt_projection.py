"""Composite-current consistency at finite frequencies, with deterministic replay."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from cascade_science.charge_moments import Incompatible, certify
from cascade_science.current_projection import form, gap, positive, search, setup
from science_ipt_ctcheck import read
from science_ipt_moments import ID, RULES, Q12, lower, upper
from science_ipt_runs import CONTROL, digest, json_dump, prepare
from science_ipt_weights import write_csv


TESTS = {"calibrated": ("1e-8", "1e-5", ".01"), **RULES}


def identifier(r):
    return r["model"], float(r["nu"]), int(r["start"]), int(r["trial"]), int(r["level"])


def verdict(w, rule, *, replay=None):
    """Classify by the first contradiction. Report a bound in units of 1e-12."""
    tol = TESTS[rule]
    task = dict(**{k: w[k] for k in ID}, size=w["data"]["size"], rule=rule,
                excluded=True, method="", value=None, index=None, trial_vector="")
    try:
        r = certify(w["data"], w["beta"], w["u"], *tol[:2], mu_f=w["mf"],
                    emu=tol[2], variance=w["cap"])
    except Incompatible as e:
        return dict(task, method=str(e))
    worst, name = min((v.b, k) for k, v in r.items() if k.startswith(("P", "H")))
    if worst < 0:
        return dict(task, method="facet_"+name, value=-upper(worst))
    if r["difference"].a > 0:
        return dict(task, method="positive", value=lower(r["difference"].a))
    if r["difference"].b < 0:
        return dict(task, method="negative", value=-upper(r["difference"].b))
    problem = setup(w, tol)
    if replay is None:
        first = {256: 0, 512: 1, 1024: 2, 2048: 3}[w["data"]["size"]]
        indices = [t for t in (first, first-1, first+1, first-2) if 0 <= t < len(problem.data)]
        _, i, vector, _ = search(problem, indices)
    else:
        i = int(replay["index"])
        vector = json.loads(replay["trial_vector"])
    diag, off2, _ = form(problem, i, vector)
    bound = gap(diag, off2)
    if bound > 0 and not positive(diag, off2):
        raise ArithmeticError("Failed strict positivity")
    return dict(task, method="current", index=problem.data[i].j, value=lower(bound),
                trial_vector=json.dumps([i, vector], separators=(",", ":")), excluded=bound > 0)


def trajectory(job):
    name, root, out, tests, levels, replay = job
    target = out/name
    dst = target/"proof.csv"
    if replay:
        saved = read(dst)
    else:
        target.mkdir()
    results = []
    done = set()
    with (root/name/"statistics.jsonl").open() as s:
        for line in s:
            w = json.loads(line)
            if w["level"] not in levels:
                continue
            for rule in tests:
                if (w["data"]["size"] == 256) != (rule == "wide"):
                    continue
                identity = identifier(w), rule
                if identity in done or w["model"] != name:
                    raise ValueError("Input series mismatch")
                done.add(identity)
                params = None
                if replay and saved[len(results)]["method"] == "current":
                    j, vector = json.loads(saved[len(results)]["trial_vector"])
                    params = dict(index=j, trial_vector=json.dumps(vector))
                row = verdict(w, rule, replay=params)
                results.append(row)
    if not results:
        raise ValueError("No usable states")
    if replay:
        if [{k: "" if v is None else str(v) for k, v in r.items()} for r in results] != saved:
            raise ArithmeticError("Different replay")
    else:
        write_csv(dst, results)
    return name, len(results), sum(1 for r in results if not r["excluded"])


def summary(out, source, settings, replay):
    all_rows, drifts, keys = defaultdict(list), {}, set()
    for name in settings["models"]:
        for d in read(source/name/"checks.csv"):
            drifts[identifier(d)] = tuple(float(d[f]) for f in ("dg", "ds", "dmf"))
        for r in read(out/name/"proof.csv"):
            key = identifier(r)
            if (key, r["rule"]) in keys:
                raise ValueError("Duplicate state")
            keys.add((key, r["rule"]))
            all_rows[int(r["level"]), r["rule"]].append(r)
    table, survivors = [], []
    families = {name for name in settings["models"]}
    for (level, rule), sample in sorted(all_rows.items()):
        def stable(r):
            k = identifier(r)
            return (level not in (0, 1, 4, 5) or
                    all(0 <= h <= float(t) for h, t in zip(drifts[k[:-1]+(1 if level < 2 else 5,)],
                                                            TESTS[rule], strict=True)))

        counts = Counter()
        groups = defaultdict(list)
        for r in sample:
            k = identifier(r)
            good = r["excluded"] == "True"
            tag = "facet" if r["method"].startswith("facet_") else r["method"]
            if tag not in ("facet", "current", "positive", "negative"):
                raise ValueError("Inspect an earlier contradiction before aggregation")
            if good:
                counts[tag] += 1
            else:
                survivors.append(r)
            groups[k[:2]].append((good, stable(r)))
        if {k[0] for k in groups} != families:
            raise ValueError("Missing model")
        all_bad = {k for k, group in groups.items() if all(v[0] for v in group)}
        current = [int(r["value"]) for r in sample if r["method"] == "current"]
        table.append(dict(level=level, rule=rule, states=len(sample), keys=len(groups),
                          trials=sum(int(r["trial"]) >= 0 for r in sample),
                          stable=sum(stable(r) for r in sample) if level in (0, 1, 4, 5) else None,
                          excluded=sum(counts.values()), all_excluded=len(all_bad),
                          matched=sum(all(v[0] and v[1] for v in entries) for entries in groups.values())
                          if level in (0, 1, 4, 5) else None,
                          neutral=sum(k[1] == 0 for k in all_bad), current_min=min(current, default=None),
                          **{k: counts[k] for k in ("facet", "positive", "negative", "current")}))
    if {(l, t) for l in settings["levels"] for t in settings["tests"]} != all_rows.keys():
        raise ValueError("Missing level")
    result = dict(rows=len(keys), scale=Q12, unresolved=len(survivors), counts=table)
    if replay:
        if result != json.loads((out/"summary.json").read_text()):
            raise ArithmeticError("Mismatch in summary")
    else:
        json_dump(out/"summary.json", result)
        write_csv(out/"counts.csv", table)
        if survivors:
            write_csv(out/"survivors.csv", survivors)
    print(len(keys), len(survivors), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", type=Path, default=Path("outputs/moments"))
    ap.add_argument("--levels", nargs="+", type=int, default=[4, 5])
    ap.add_argument("--tests", nargs="+", choices=TESTS, default=["calibrated", "coarser"])
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((a.source/"run.json").read_text())["settings"]
    rules = {k: list(v) for k, v in TESTS.items()}
    if not 1 <= a.workers <= 12:
        ap.error("Choose 1–12 workers")
    if a.replay:
        settings = json.loads((a.out/"run.json").read_text())["settings"]
        if settings["rules"] != rules:
            raise ValueError("Different tolerances")
    else:
        names = a.models or sorted(cfg["models"], key=lambda k: (k != CONTROL, k))
        if (not set(names) <= set(cfg["models"]) or len(set(names)) != len(names)
                or not set(a.levels) <= set(range(6)) or len(set(a.levels)) != len(a.levels)
                or len(set(a.tests)) != len(a.tests)):
            raise ValueError("Invalid study group")
        settings = dict(levels=a.levels, models=names, tests=a.tests, rules=rules, workers=a.workers, seed=None)
    hashes = {str(p.relative_to(a.source)): digest(p) for name in settings["models"]
              for p in (a.source/name/"statistics.jsonl", a.source/name/"checks.csv")}
    if a.replay:
        if hashes != settings["inputs"]:
            raise ValueError("Different input reports")
    else:
        prepare(a.out, inputs=hashes, **settings)
    jobs = [(name, a.source, a.out, settings["tests"], settings["levels"], a.replay)
            for name in settings["models"]]
    with ProcessPoolExecutor(a.workers) as pool:
        for answer in pool.map(trajectory, jobs):
            print(*answer, flush=True)
    summary(a.out, a.source, settings, a.replay)


if __name__ == "__main__":
    main()
