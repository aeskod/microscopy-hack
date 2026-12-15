"""Run the first Cascade Hunters science experiment using only local data."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cascade_science.experiment import run
from cascade_science.plots import plot_fits, plot_pseudo


def write_rows(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/science"))
    parser.add_argument("--sobol-power", type=int, default=9, choices=range(2, 13),
                        metavar="{2..12}")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--draws", type=int, default=128)
    args = parser.parse_args()
    root = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
    if not root.is_absolute() or not root.is_dir():
        parser.error("CASCADE_HUNTERS_DATA must point to an absolute local dataset directory")
    root, output = root.resolve(), args.output.resolve()
    if output.is_relative_to(root):
        parser.error("output must be outside CASCADE_HUNTERS_DATA")
    if args.draws < 1 or args.seed < 0:
        parser.error("draws must be positive and seed must be nonnegative")
    output.mkdir(parents=True, exist_ok=True)
    summary, maps, ranks, profiles, trials, pairs, regions = run(
        root, output, args.sobol_power, args.seed, args.draws)
    for name, rows in (("wong_ranks", ranks), ("nuisance_design", profiles),
                       ("pseudo_trials", trials), ("similar_pairs", pairs),
                       ("residual_regions", regions)):
        write_rows(output / f"{name}.csv", rows)
    plot_fits(maps, summary["fits"], output / "wong_fits.png")
    plot_pseudo(summary["pseudo"], output / "pseudo_recovery.png")
    with (output / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
