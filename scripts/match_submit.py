"""Generate or validate a local four-column submission for the 240 public test maps."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import csv
from dataclasses import asdict
import json
from math import isfinite
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

import cascade_hunters as ch


FIELDS = ("id", "theta", "eps", "w0w1")
TEST_COUNT = 240


def official_test_ids():
    """Get the official public IDs from the local snapshot in dataset order."""
    ids = ch.pseudo_ids("test")
    if len(ids) != TEST_COUNT or len(set(ids)) != TEST_COUNT:
        raise ValueError(f"the test snapshot must contain exactly {TEST_COUNT} unique IDs")
    if any(re.fullmatch(r"pe_[0-9]{4}", pid) is None for pid in ids):
        raise ValueError("the test snapshot contains an invalid pseudo-experiment ID")
    return ids


def validate_submission(path, expected_ids):
    """Check the four required CSV fields and one prediction per expected ID."""
    expected = set(expected_ids)
    seen = set()
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.reader(source, strict=True)
        if next(rows, None) != list(FIELDS):
            raise ValueError(f"expected CSV header {','.join(FIELDS)}")
        for row in rows:
            if len(row) != len(FIELDS):
                raise ValueError(f"CSV line {rows.line_num} must have four fields")
            pid, *parameters = row
            if pid not in expected:
                raise ValueError(f"unexpected test ID {pid!r}")
            if pid in seen:
                raise ValueError(f"duplicate test ID {pid!r}")
            try:
                valid = all(isfinite(float(value)) for value in parameters)
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(f"non-finite or nonnumeric prediction for {pid}")
            seen.add(pid)
    missing = sorted(expected - seen)
    if missing:
        raise ValueError(f"missing {len(missing)} test IDs, starting with {missing[0]}")
    return len(seen)


@contextmanager
def _temporary_path(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.",
                            suffix=".tmp", delete=False) as temporary:
        path = Path(temporary.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def _parameters(candidate):
    return {"theta": float(candidate.theta), "eps": float(candidate.eps),
            "w0w1": float(candidate.w0w1)}


def _near_score_gap(ranking):
    winner = ranking[0]
    for candidate in ranking[1:]:
        # Match the near-hit cutoffs in cascade_hunters.score.
        if (abs(candidate.theta - winner.theta) > 0.021
                or abs(candidate.eps - winner.eps) > 1.0001
                or abs(candidate.w0w1 - winner.w0w1) >= 1e-6):
            return float(winner.score - candidate.score)
    return None


def _write_submission(output, ids, matcher, *, method, diagnostics=None, top_k=5, progress_every=0):
    limit = None if diagnostics else 1
    total = len(ids)
    diagnostics_stage = _temporary_path(diagnostics) if diagnostics else nullcontext()
    with _temporary_path(output) as staged_csv, diagnostics_stage as staged_diagnostics:
        with ExitStack() as streams:
            sink = streams.enter_context(staged_csv.open("w", encoding="utf-8", newline=""))
            writer = csv.DictWriter(sink, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            detail = None
            if staged_diagnostics is not None:
                detail = streams.enter_context(staged_diagnostics.open("w", encoding="utf-8"))
            for completed, pid in enumerate(ids, 1):
                sample = ch.load_pseudo(pid, "test")
                meta = sample["meta"]
                if meta["id"] != pid:
                    raise ValueError(f"test metadata ID does not match directory {pid}")
                measurements = {name: sample[name] for name in ("bias", "gate", "didv", "current")}
                ranking = matcher.rank(measurements, method=method, limit=limit)
                if not ranking or not isfinite(ranking[0].score):
                    raise ValueError(f"no finite match score for test ID {pid}")
                writer.writerow({"id": pid, **_parameters(ranking[0])})
                if detail is not None:
                    gap = float(ranking[0].score - ranking[1].score) if len(ranking) > 1 else None
                    record = {
                        "id": pid, "level": meta["level"], "method": method,
                        "score_gap": gap, "near_score_gap": _near_score_gap(ranking),
                        "candidates": [
                            {"name": candidate.name, "score": float(candidate.score),
                             "calibration": asdict(candidate.calibration), **_parameters(candidate)}
                            for candidate in ranking[:top_k]
                        ],
                    }
                    detail.write(json.dumps(record, allow_nan=False) + "\n")
                if progress_every and (completed % progress_every == 0 or completed == total):
                    print(f"Matched {completed}/{total} test maps", file=sys.stderr, flush=True)
        count = validate_submission(staged_csv, ids)
        if staged_diagnostics is not None:
            staged_diagnostics.replace(diagnostics)
        staged_csv.replace(output)
    return count


def _destination(path, dataset):
    destination = path.expanduser().resolve()
    if destination.is_relative_to(dataset):
        raise ValueError(f"output path is inside the read-only dataset: {destination}")
    if destination.exists() and not destination.is_file():
        raise ValueError(f"output path is not a regular file: {destination}")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="local submission CSV")
    parser.add_argument("--method", default="probe", help="matcher method (default: probe)")
    parser.add_argument("--diagnostics", type=Path, help="optional JSONL with ranked matches")
    parser.add_argument("--top-k", type=int, default=5, help="candidates per diagnostic row (default: 5)")
    parser.add_argument("--progress-every", type=int, default=0,
                        help="report progress to stderr every N maps (default: disabled)")
    parser.add_argument("--validate-only", action="store_true", help="validate an existing CSV")
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.progress_every < 0:
        parser.error("--progress-every must be nonnegative")
    if args.validate_only and args.diagnostics:
        parser.error("--diagnostics requires generation mode")

    try:
        dataset = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
        if not dataset.is_absolute() or not (dataset / "pseudo" / "test").is_dir():
            raise ValueError("set CASCADE_HUNTERS_DATA to the absolute path of the local official dataset")
        ids = official_test_ids()
        if args.validate_only:
            count = validate_submission(args.output.expanduser(), ids)
            print(f"Validated {count} official test IDs in {args.output}")
            return

        output = _destination(args.output, dataset.resolve())
        diagnostics = _destination(args.diagnostics, dataset.resolve()) if args.diagnostics else None
        if diagnostics and (diagnostics.is_relative_to(output) or output.is_relative_to(diagnostics)):
            raise ValueError("CSV and diagnostic outputs require distinct file paths")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from cascade_matcher.matcher import Matcher

        count = _write_submission(output, ids, Matcher(), method=args.method,
                                  diagnostics=diagnostics, top_k=args.top_k,
                                  progress_every=args.progress_every)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"Wrote and validated {count} official test IDs in {output}")
    if diagnostics:
        print(f"Wrote ranked diagnostics to {diagnostics}")


if __name__ == "__main__":
    main()
