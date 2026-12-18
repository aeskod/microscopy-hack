"""Evaluate Cascade Hunters methods on official dev maps or local synthetic maps."""

import argparse
import json
import os
from pathlib import Path
import sys

if __package__:
    from .download_data import DATA
else:
    from download_data import DATA


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "synthetic"), default="dev")
    parser.add_argument("--method", action="append", help="Repeat to compare methods (default: baseline, affine)")
    parser.add_argument("--seed", type=int, help="Synthetic RNG seed (default: 412835)")
    parser.add_argument("--repeats", type=int, help="Cases per synthetic level and profile (default: 20)")
    parser.add_argument("--output", type=Path, help="JSON output file (default: stdout)")
    parser.add_argument("--progress-every", type=int, default=0, help="Print progress every N cases to stderr")
    args = parser.parse_args(argv)
    if args.split == "dev" and (args.seed is not None or args.repeats is not None):
        parser.error("--seed and --repeats require --split synthetic")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.progress_every < 0:
        parser.error("--progress-every must be non-negative")
    methods = args.method or ["baseline", "affine"]
    if len(set(methods)) != len(methods):
        parser.error("Each --method can be supplied only once")

    data_dir = Path(os.environ.get("CASCADE_HUNTERS_DATA", DATA)).expanduser().resolve()
    if not data_dir.is_dir():
        parser.error(f"Local CASCADE_HUNTERS_DATA directory does not exist: {data_dir}")
    output = args.output.expanduser().resolve() if args.output is not None else None
    if output is not None:
        if output.is_relative_to(data_dir) or output.is_relative_to(DATA.resolve()):
            parser.error("Write --output outside the Cascade Hunters source data directory")
    os.environ["CASCADE_HUNTERS_DATA"] = str(data_dir)
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))

    from cascade_matcher.benchmark import REPLAY_REPEATS, REPLAY_SEED, dev_cases, evaluate, synthetic_cases
    from cascade_matcher.matcher import Matcher

    matcher = Matcher()
    settings = dict(split=args.split, theory_candidates=len(matcher.baseline.cand))
    if args.split == "dev":
        cases = dev_cases()
    else:
        seed = REPLAY_SEED if args.seed is None else args.seed
        repeats = REPLAY_REPEATS if args.repeats is None else args.repeats
        settings.update(seed=seed, repeats_per_level_profile=repeats)
        cases = synthetic_cases(matcher.baseline, seed=seed, repeats=repeats)

    def progress(done):
        if args.progress_every and done % args.progress_every == 0:
            print(f"{args.split}: {done} cases scored", file=sys.stderr, flush=True)

    result = evaluate(matcher, cases, methods=methods, progress=progress)
    serialized = json.dumps(dict(settings=settings, **result), indent=2, allow_nan=False) + "\n"
    if output is None:
        sys.stdout.write(serialized)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    for method, details in result["methods"].items():
        summary = details["overall"]
        print(f"{method}: {summary['exact']} exact, {summary['near']} near of {summary['n']}, "
              f"{summary['weighted_score']:.2f} weighted", file=sys.stderr)


if __name__ == "__main__":
    main()
