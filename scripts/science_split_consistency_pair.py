"""Post-hoc sensitivity at the Wong winners, keeping the original thresholds."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from science_split_consistency import (BIAS, NU, PROJECT, JointSearch, file_info, hypotheses,
                                       load_theory, render, save_csv, side_masks, simulate)


def run(root, base, output, seed, count):
    report = json.loads((base / "summary.json").read_text())
    for folder, files in ((root, report["inputs"]), (PROJECT, report["code"])):
        for item in files:
            if file_info(folder / item["path"], folder) != item:
                raise ValueError(f"Source changed: {item['path']}")
    theory = load_theory(root)
    settings = hypotheses(report["power"], report["sobol_seed"])
    main = report["results"][f"full_{len(settings)}"]
    e, h = (main["wong"]["split"][side]["index"] for side in ("electron", "hole"))
    if e == h or seed == report["seed"]:
        raise ValueError("Need distinct winners and a new seed")
    groups = {"same_e": (e, e), "same_h": (h, h), "different": (e, h)}
    rows = []
    maps = np.empty((2 * len(groups) * count, len(NU), len(BIAS)))
    for level in ("mild", "strong"):
        for rep in range(count):
            for group, (i, j) in groups.items():
                # Pair distortions across the three cases for the same replicate.
                rng = np.random.default_rng([seed, int(level == "strong"), rep])
                maps[len(rows)], _ = simulate(theory, NU, BIAS, level, i, j, rng)
                rows.append(dict(level=level, rep=rep, group=group, true_electron=i, true_hole=j))
    search = JointSearch(maps, side_masks(NU, BIAS))
    for k in range(0, len(settings), 4):
        search.update(np.stack([render(theory, NU, BIAS, s) for s in settings[k:k+4]]))
    scores = search.snapshot()
    for k, row in enumerate(rows):
        row.update({name: col[k].item() for name, col in scores.items()})
        row["threshold"] = main["controls"][row["level"]]["threshold"]
        row["alarm"] = row["delta"] > row["threshold"]
    save_csv(output / "pair.csv", rows)
    summary = {"seed": seed, "count": count, "groups": groups,
               "source": file_info(base / "summary.json", base),
               "script": file_info(Path(__file__).resolve(), PROJECT)}
    for level in ("mild", "strong"):
        summary[level] = {}
        for group in groups:
            selected = [r for r in rows if r["level"] == level and r["group"] == group]
            summary[level][group] = {
                "alarms": sum(r["alarm"] for r in selected),
                "median_delta": float(np.median([r["delta"] for r in selected])),
                "both_exact": sum(r["split_electron"] == r["true_electron"]
                                  and r["split_hole"] == r["true_hole"] for r in selected),
            }
    with (output / "pair.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--count", type=int, default=256)
    args = parser.parse_args()
    root = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
    output = args.base.resolve() / "pair"
    if not root.is_absolute() or not root.is_dir() or output.is_relative_to(root.resolve()):
        parser.error("Provide an absolute local CASCADE_HUNTERS_DATA and a separate run directory")
    if args.count < 1 or args.seed < 0:
        parser.error("Count must be positive and seed nonnegative")
    output.mkdir(exist_ok=False)
    run(root, args.base, output, args.seed, args.count)
