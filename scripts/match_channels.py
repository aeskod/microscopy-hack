"""Compare single and fused channels with and without post-alignment 2D FFT."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from time import perf_counter

if __package__:
    from .download_data import DATA, REVISION
else:
    from download_data import DATA, REVISION

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def provenance():
    def revision(folder):
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=folder, text=True).strip()

    sources = [Path(__file__).resolve(), *sorted((ROOT / "src/cascade_matcher").glob("*.py")), ROOT / "uv.lock"]
    return dict(command=shlex.join(["uv", "run", "--locked", "python", *sys.argv]),
                head=revision(ROOT), generator=revision(ROOT / "external/cascade-hunters"),
                sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                python=platform.python_version(), platform=platform.platform(),
                cpu=(subprocess.check_output(["system_profiler", "SPHardwareDataType"], text=True)
                     .split("Chip: ")[-1].splitlines()[0].strip() if sys.platform == "darwin"
                     else platform.processor() or platform.machine()),
                veclib_threads=os.environ.get("VECLIB_MAXIMUM_THREADS"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("didv", "current", "both", "all"), default="all")
    parser.add_argument("--split", choices=("dev", "synthetic", "all"), default="all")
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--repeats", type=int, default=20, help="Per synthetic level/profile")
    parser.add_argument("--current-noise", type=float, help="Synthetic stress test only: current noise SD in nA")
    parser.add_argument("--output", type=Path, required=True, help="New directory for JSON and TSV")
    args = parser.parse_args()
    data = Path(os.environ.get("CASCADE_HUNTERS_DATA", DATA)).expanduser().resolve()
    out = args.output.expanduser().resolve()
    if not data.is_dir() or args.seed < 0 or args.repeats < 1:
        parser.error("Check local data path, non-negative seed and positive repeats")
    if args.current_noise is not None and (args.split != "synthetic" or
                                           not math.isfinite(args.current_noise) or args.current_noise < 0):
        parser.error("--current-noise requires --split synthetic and a finite non-negative SD")
    if out.exists() or out.is_relative_to(data) or out.is_relative_to(DATA.resolve()):
        parser.error("Choose a fresh output directory outside the data snapshot")
    os.environ["CASCADE_HUNTERS_DATA"] = str(data)

    from cascade_matcher import Matcher
    from cascade_matcher.benchmark import PARAMETERS, dev_cases, synthetic_cases
    from cascade_matcher.channels import MODES, SIGMA_BIAS_MV, SIGMA_GATE_V, evaluate_channels

    modes = tuple(MODES) if args.mode == "all" else (args.mode,)
    channels = tuple(dict.fromkeys(ch for mode in modes for ch in MODES[mode]))
    splits = ("dev", "synthetic") if args.split == "all" else (args.split,)
    settings = dict(**provenance(), data=str(data), expected_revision=REVISION, modes=modes,
                    splits=splits, seed=args.seed, repeats_per_level_profile=args.repeats,
                    sigma_bias_mV=SIGMA_BIAS_MV, sigma_gate_V=SIGMA_GATE_V,
                    current_noise_override_nA=args.current_noise)
    start = perf_counter()
    matcher = Matcher()
    settings.update(init_seconds=perf_counter() - start, theory_candidates=len(matcher.names))
    out.mkdir(parents=True)
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    def progress(n):
        if n % 10 == 0:
            print(f"{split}: {n} cases", file=sys.stderr, flush=True)

    with (out / "summary.tsv").open("w", encoding="utf-8") as table:
        def emit(*fields):
            print(*fields, sep="\t", flush=True)
            print(*fields, sep="\t", file=table, flush=True)

        emit("split", "method", "n", "exact", "near", "weighted", "MAE_theta", "MAE_eps", "MAE_w0w1", "seconds")
        for split in splits:
            start = perf_counter()
            cases = (dev_cases(channels=channels) if split == "dev" else
                     synthetic_cases(matcher.baseline, seed=args.seed, repeats=args.repeats,
                                     current_noise=args.current_noise))
            report = evaluate_channels(matcher, cases, modes, progress)
            report["wall_seconds"] = perf_counter() - start
            (out / f"{split}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            for name, details in report["methods"].items():
                stats = details["overall"]
                emit(split, name, stats["n"], stats["exact"], stats["near"], f'{stats["weighted_score"]:.4f}',
                     *(f'{stats["mean_absolute_error"][k]:.8g}' for k in PARAMETERS),
                     f'{details["ranking_seconds"]:.3f}')


if __name__ == "__main__":
    main()
