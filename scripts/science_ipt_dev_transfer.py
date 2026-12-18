"""External check on the new public dev split, retaining the older theory atlas."""
import argparse
from pathlib import Path
import os
import platform
import sys

import numpy as np
import scipy
from cascade_hunters.io import data_dir
from cascade_hunters.score import score

from cascade_matcher import Matcher
from cascade_matcher.benchmark import PARAMETERS, dev_cases
from cascade_matcher.physical import PhysicalSearch
from science_ipt_probe_impact import (MODES, build_library, comparison, read_atlas,
                                      score_library)
from science_ipt_runs import DATA_ID, ROOT, digest, json_dump
from science_ipt_weights import write_csv

NEW = "1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc"
DEFAULT = ["archive_raw", "archive_matched", "cpu", "fp64", "hybrid", "half", "quarter",
           "eighth", "reduced", "sixteenth", "narrow", "eighth_verified", "narrow_verified"]


def manifest(root, folders):
    entries = {}
    for folder in folders:
        for f in sorted((root/folder).rglob("*")):
            key = f.relative_to(root)
            if f.is_file() and not any(s.startswith(".") for s in key.parts):
                entries[key.as_posix()] = digest(f)
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--old", type=Path, default=Path("data/cascade-hunters"))
    p.add_argument("--atlas", type=Path, default=Path("outputs/resolution_full02"))
    p.add_argument("--expect", default="12588eed58dafe2417b05d4a7192a8793a1e90934ee3b3da0da28ab34411af27", help="Pin the new dev answers digest")
    p.add_argument("--modes", nargs="+", choices=MODES, default=DEFAULT)
    args = p.parse_args()
    new = data_dir()
    if new.resolve() == args.old.resolve() or args.out.resolve().is_relative_to((ROOT/"data").resolve()):
        raise ValueError("Need separate input snapshots and a fresh output")
    scope = ("theory/ipt", "pseudo/dev", "experiment/wong2020", "experiment/oh2021",
             "experiment/zhang2026", "experiment/hu2025", "experiment/choi2021natphys")
    old, now = [manifest(x, scope) for x in (args.old, new)]
    changed = sorted(k for k in old.keys() | now.keys() if not k.startswith("pseudo/") and
                     old.get(k) != now.get(k))
    if any(k.startswith("theory/") for k in changed):
        raise ValueError("Released templates changed since atlas")
    if args.expect and now["pseudo/dev/answers.csv"] != args.expect:
        raise ValueError("Altered labels")
    ids, collisions = {}, {}
    for tag, d in (("old", old), ("new", now)):
        ids[tag] = {k.split("/")[2] for k in d if k.endswith("/didv.npy")}
    for k in ("didv", "current"):
        x, y = ({v for f, v in d.items() if f.endswith("/"+k+".npy")} for d in (old, now))
        collisions[k] = len(x & y)
    if any(len(x) != 60 for x in ids.values()) or ids["old"] & ids["new"] or any(collisions.values()):
        raise ValueError("Sample duplication or unexpected split")
    dev = list(dev_cases())
    matcher = Matcher()
    labels = {r["name"]: {k: r[k] for k in PARAMETERS} for r in matcher.baseline.index}
    if set(c.id for c in dev) != ids["new"] or len(labels) != 86 or any(
            labels[c.answer["cascade"]] != {k: c.answer[k] for k in PARAMETERS} for c in dev):
        raise ValueError("Check input keys")
    hashes = {name: now[f"theory/ipt/{name}.npz"] for name in matcher.names}
    atlas = read_atlas(args.atlas, hashes)
    files = [Path(sys.modules[name].__file__) for name in [
        "cascade_hunters.io", "cascade_hunters._pseudoexp", "cascade_hunters.baseline",
        "cascade_hunters.score", "cascade_matcher.physical", "cascade_matcher.matcher",
        "cascade_matcher.benchmark", "scripts.science_ipt_resolution_atlas", "science_ipt_probe_impact",
        "science_ipt_runs", "science_ipt_weights", __name__]]
    args.out.mkdir(parents=True, exist_ok=False)
    json_dump(args.out/"run.json", dict(command=sys.argv, revision=os.environ.get("STUDY_REVISION"),
              data=NEW, atlas_snapshot=DATA_ID, seed=None, python=platform.python_version(),
              safe_scope=scope, changed=changed, matching_hashes=collisions, old=old, current=now,
              platform=platform.platform(), cpu=Path("/proc/cpuinfo").read_text().split("model name")[1]
                      .splitlines()[0].strip(), numpy=np.__version__, scipy=scipy.__version__,
              affinity=sorted(os.sched_getaffinity(0)), modes=args.modes,
              code={f.name: digest(f) for f in files}, uv_lock=digest(ROOT/"uv.lock"),
              provenance={str(f): digest(f) for f in (args.atlas/"run.json", args.atlas/"results.json")}))
    print("updated", changed, "answers", now["pseudo/dev/answers.csv"], flush=True)
    rows, baseline = [], None
    if args.modes[0] != "archive_raw" or len(set(args.modes)) != len(args.modes):
        p.error("Begin with the unaltered archive and use unique modes")
    for key in args.modes:
        level, treatment = MODES[key]
        matcher._physical = PhysicalSearch(matcher)
        candidates, coverage = {}, {}
        if key != "archive_raw":
            matcher._physical.cascades.clear()
            candidates, coverage, _ = build_library(matcher.names, hashes, level, treatment, atlas)
            matcher._physical.cascades = list(candidates.values())
        result = score_library(matcher, dev, [], candidates, labels)
        report = result["probe"]
        approved = score({k: labels[max(v, key=lambda u: u[1])[0]] for k, v in result["probe_scores"].items()},
                         {c.id: c.answer for c in dev})
        score0 = report["overall"]
        if abs(approved["overall"]*100-score0["weighted_score"]) > 1.e-7:
            raise ValueError("Benchmark and scorer differ")
        if baseline is None:
            baseline = report
        contrasts = comparison(baseline, report)
        result.update(coverage=coverage, official=approved, comparison=contrasts)
        json_dump(args.out/(key+".json"), result)
        row = dict(mode=key, exact=score0["exact"], near=score0["near"], score=approved["overall"]*100,
                   **contrasts["switches"], misses=" ".join(r["id"] for r in report["cases"] if not r["near"]))
        rows.append(row)
        print(row, flush=True)
        del candidates
        matcher._physical = None
    write_csv(args.out/"results.csv", rows)
    json_dump(args.out/"digest.json", {f.name: digest(f) for f in sorted(args.out.iterdir())})


if __name__ == "__main__":
    main()
