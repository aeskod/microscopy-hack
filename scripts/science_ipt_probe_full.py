"""Run the stock probe with a predetermined filling row replaced for every candidate."""
import argparse
from dataclasses import replace
from pathlib import Path
import os

from cascade_hunters.io import data_dir
from cascade_hunters.score import score
import numpy as np

from cascade_matcher import Matcher
from cascade_matcher.benchmark import dev_cases, PARAMETERS
from cascade_matcher.physical import PhysicalSearch
from science_ipt_probe_impact import read_atlas, build_library, score_library
from science_ipt_qmc_data import finish, record, NEW
from science_ipt_runs import DATA_ID, digest, json_dump
from science_ipt_weights import write_csv


def patched(origin, insert, index):
    if (not np.array_equal(origin.nu, insert.nu) or not np.array_equal(origin.w, insert.w)
            or max(abs(origin.nu-np.rint(origin.nu*10)/10)) > .0001):
        raise ValueError("Incompatible theory keys")
    rows = np.isin(np.rint(abs(origin.nu)*10), index)
    f, c = origin.Af.copy(), origin.Ac.copy()
    f[rows], c[rows] = insert.Af[rows], insert.Ac[rows]
    return replace(origin, Af=f, Ac=c), int(np.sum(rows & (origin.nu >= 0)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--old", type=Path, default=Path("data/cascade-hunters"))
    p.add_argument("--atlas", type=Path, default=Path("outputs/resolution_full02"))
    p.add_argument("--nodes", nargs="+", type=int, choices=range(41), default=[29])
    p.add_argument("--level", default="eighth", choices=["eighth", "quarter", "narrow"])
    args = p.parse_args()
    new = data_dir().resolve()
    sample = {}
    files = {}
    for tag, root in [(DATA_ID, args.old.resolve()), (NEW, new)]:
        os.environ["CASCADE_HUNTERS_DATA"] = str(root)
        data_dir.cache_clear()
        if data_dir().resolve() != root:
            raise ValueError("Cached dataset path")
        sample[tag] = list(dev_cases())
        for f in (root/"pseudo/dev").rglob("*"):
            if f.is_file() and f.suffix in (".npy", ".csv", ".json"):
                files[tag+"/"+f.relative_to(root).as_posix()] = digest(f)
    if any(len(t) != 60 for t in sample.values()) or len({r.id for b in sample.values() for r in b}) != 120:
        raise ValueError("Need both releases and disjoint IDs")
    matcher = Matcher()
    labels = {r["name"]: {k: r[k] for k in PARAMETERS} for r in matcher.baseline.index}
    h = {n: digest(new/"theory/ipt"/(n+".npz")) for n in matcher.names}
    if h != {n: digest(args.old/"theory/ipt"/(n+".npz")) for n in matcher.names}:
        raise ValueError("Two snapshots must have the same theory archive")
    atlas = read_atlas(args.atlas, h)
    for f in ("results.json", "run.json", "inputs.json"):
        files[str(args.atlas/f)] = digest(args.atlas/f)
    record(args.out, files, theory=h, dev_snapshots=list(sample), nodes=args.nodes, level=args.level)
    old, fresh = (build_library(matcher.names, h, l, "matched", atlas)[0]
                  for l in ("archive", args.level))
    results = []
    for mode, (a, b) in {"put": (old, fresh), "restore": (fresh, old)}.items():
        search = PhysicalSearch(matcher)
        search.cascades.clear()
        count = 0
        for name in matcher.names:
            cascade, n = patched(a[name], b[name], args.nodes)
            count += n
            search.cascades.append(cascade)
        if not np.array_equal([c.nu[-1] for c in search.cascades], search.supports):
            raise ValueError("Changed gate calibration support")
        matcher._physical = search
        for tag, dev in sample.items():
            output = score_library(matcher, dev, [], {}, labels)
            rows = output["probe"]["cases"]
            official = score({r["id"]: r["prediction"] for r in rows},
                             {c.id: c.answer for c in dev})
            if any(r["ranked_count"] != 86 for r in rows):
                raise ValueError("Missing competitor")
            json_dump(args.out/f"{mode}_{tag[:7]}.json", dict(**output, official=official))
            result = dict(mode=mode, dev=tag[:7], replaced=count,
                          exact=sum(r["exact"] for r in rows), near=sum(r["near"] for r in rows),
                          score=official["overall"]*100,
                          changed=" ".join(r["id"] for r in rows if not r["exact"]),
                          misses=" ".join(r["id"] for r in rows if not r["near"]))
            results.append(result)
            print(result, flush=True)
        search.template_sets.clear()
        matcher._physical = None
        del search
    write_csv(args.out/"summary.csv", results)
    finish(args.out)


if __name__ == "__main__":
    main()
