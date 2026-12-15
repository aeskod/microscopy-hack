"""Validate rank margins on an independent labeled Cascade Hunters benchmark."""

import argparse
import json
from math import ceil, sqrt
import os
from pathlib import Path


def _load(paths, method):
    benchmarks = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    rows = [row for benchmark in benchmarks for row in benchmark["methods"][method]["cases"]]
    return [benchmark["settings"] for benchmark in benchmarks], rows


def _rate(rows, field):
    n = len(rows)
    hits = sum(row[field] for row in rows)
    if not n:
        return {"n": 0, "hits": 0, "rate": None, "wilson_95": None}
    proportion = hits / n
    z = 1.96
    denominator = 1 + z**2 / n
    center = (proportion + z**2 / (2 * n)) / denominator
    half = z * sqrt(proportion * (1 - proportion) / n + z**2 / (4 * n**2)) / denominator
    return {"n": n, "hits": hits, "rate": proportion,
            "wilson_95": [max(0., center - half), min(1., center + half)]}


def _bands(tuning, held_out, margin, outcome):
    margins = sorted((row[margin] for row in tuning if row[margin] is not None), reverse=True)
    if not margins:
        raise ValueError(f"no tuning values for {margin}")
    threshold = margins[ceil(.8 * len(margins)) - 1]

    def bands_for(rows):
        high = [row for row in rows if row[margin] is not None and row[margin] >= threshold]
        low = [row for row in rows if row[margin] is None or row[margin] < threshold]
        return {"high": _rate(high, outcome), "low": _rate(low, outcome), "all": _rate(rows, outcome)}

    return {"margin": margin, "cutoff": threshold, "tuning": bands_for(tuning),
            "held_out": bands_for(held_out)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--tuning", action="append", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output:
        local_data = Path(__file__).resolve().parents[1] / "data" / "cascade-hunters"
        data_dir = Path(os.environ.get("CASCADE_HUNTERS_DATA", local_data)).expanduser().resolve()
        output = args.output.expanduser().resolve()
        if output.is_relative_to(data_dir) or output.is_relative_to(local_data.resolve()):
            parser.error("write the confidence report outside the Cascade Hunters dataset")
        if output in {path.expanduser().resolve() for path in [*args.tuning, args.held_out]}:
            parser.error("write the confidence report to a separate file")
    tuning_settings, tuning = _load(args.tuning, args.method)
    held_settings, held = _load([args.held_out], args.method)
    holdout_signature = (held_settings[0]["split"], held_settings[0].get("seed"))
    tuning_signatures = {(settings["split"], settings.get("seed")) for settings in tuning_settings}
    if holdout_signature in tuning_signatures or len(tuning_signatures) != len(tuning_settings):
        parser.error("use distinct realizations for each tuning and independent benchmark")
    result = {
        "method": args.method,
        "target_retained_fraction_on_tuning": .8,
        "tuning": tuning_settings,
        "held_out": held_settings[0],
        "exact": _bands(tuning, held, "score_gap", "exact"),
        "near": _bands(tuning, held, "near_score_gap", "near"),
    }
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
