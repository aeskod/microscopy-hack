"""Recheck accepted finite-frequency projections from the original short interval inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
import json
from pathlib import Path

from cascade_science.current_limits import reverse_pivots
from cascade_science.current_projection import setup
from science_ipt_ctcheck import read
from science_ipt_moments import Q12
from science_ipt_projection import TESTS, identifier
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv


def check(job):
    source, proof, model, cfg = job
    table = read(proof/model/"proof.csv")
    expected = {(identifier(r), r["rule"]): r for r in table
                if r["method"] == "current" and r["excluded"] == "True"}
    if len(expected) != sum(r["method"] == "current" and r["excluded"] == "True" for r in table):
        raise ValueError("Duplicated projection")
    stats = source/model/"statistics.jsonl"
    if cfg["inputs"][str(stats.relative_to(source))] != digest(stats):
        raise ArithmeticError("Mismatched centers")
    result = []
    with stats.open() as f:
        for line in f:
            w = json.loads(line)
            for rule in cfg["tests"]:
                key = identifier(w), rule
                if key not in expected or int(expected[key]["size"]) != w["data"]["size"]:
                    continue
                r = expected.pop(key)
                p = setup(w, TESTS[rule])
                i, trial = json.loads(r["trial_vector"])
                shift = Q(int(r["value"]), Q12)
                if shift <= 0 or p.data[i].j != int(r["index"]):
                    raise ValueError("Invalid projection target")
                # Reproduce the entire quoted lower bound less one resolution unit.
                pivots = reverse_pivots(p, i, trial, max(0, shift-Q(1, 10**6)))
                if len(pivots) != 9 or min(pivots) <= 0:
                    raise ArithmeticError(f"Failed independent back substitution for {key}")
                result.append(dict(**{k: r[k] for k in r if k != "trial_vector"},
                                   pivot_floor=(min(pivots)*Q12).__floor__()))
    if expected:
        raise ValueError("Missing projection")
    return model, result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", type=Path, default=Path("outputs/moments"))
    ap.add_argument("--proofs", type=Path, nargs="+",
                    default=[Path("outputs/current_continuum"), Path("outputs/current_mesh")])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if not 1 <= a.workers <= 8:
        ap.error("Require one to eight workers")
    jobs, hashes, counts = [], {}, {}
    for folder in a.proofs:
        cfg = json.loads((folder/"run.json").read_text())["settings"]
        if cfg["rules"] != {k: list(v) for k, v in TESTS.items()}:
            raise ValueError("Unknown radii")
        for name in cfg["models"]:
            jobs.append((a.source, folder, name, cfg))
            path = folder/name/"proof.csv"
            hashes[str(path)] = digest(path)
        tab = folder/"counts.csv"
        hashes[str(tab)] = digest(tab)
        for r in read(tab):
            key = r["level"], r["rule"]
            if key in counts:
                raise ValueError("Duplicated grid")
            counts[key] = int(r["current"])
    prepare(a.out, inputs=hashes, workers=a.workers, rng=None)
    results = []
    with ProcessPoolExecutor(a.workers) as pool:
        for name, rows in pool.map(check, jobs):
            print(name, len(rows), flush=True)
            for r in rows:
                counts[r["level"], r["rule"]] -= 1
            results.extend(rows)
    if any(counts.values()) or not results:
        raise ArithmeticError("Different number of accepted projections")
    write_csv(a.out/"pivots.csv", results)
    summary = dict(rows=len(results), min_value=min(int(r["value"]) for r in results),
                   min_pivot=min(r["pivot_floor"] for r in results), scale=Q12)
    json_dump(a.out/"summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
