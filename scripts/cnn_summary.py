"""Check pairing and plot mean absolute errors as percentages of full ranges."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cnn_bench import HALF, KEYS, SEEDS, folds
from cnn_report import METHODS, SPLITS


def summarize(out):
    records = {}
    held = folds(86)
    with (out/"pred.csv").open() as f:
        for r in csv.DictReader(f):
            split, seed, method = r["split"], int(r["seed"]), r["method"]
            fold, group = int(r["fold"]), int(r["group"])
            assert split in SPLITS and seed in SEEDS and method in METHODS
            if split == "group":
                assert 1 <= fold <= 5 and group in held[fold-1]
            else:
                assert fold == 0
            key = split, seed, method
            rows = records.setdefault(key, {})
            uid = r["id"]
            assert uid not in rows
            rows[uid] = [float(r[p+k]) for p in ("", "p_") for k in KEYS]
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.6), sharey=True, layout="constrained")
    with (out/"summary.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "method", *SEEDS, "mean_pct", "sd_pct", *KEYS])
        maximum = 0.
        for ax, (split, title) in zip(axes, SPLITS.items()):
            ref = records["dev" if split == "dev" else "new", SEEDS[0], "mean"]
            ids = sorted(ref)
            assert len(ids) == (60 if split == "dev" else 1032)
            truth = np.array([ref[i][:3] for i in ids])
            for m, method in enumerate(METHODS):
                errors = []
                for seed in SEEDS:
                    rows = records[split, seed, method]
                    assert rows.keys() == ref.keys()
                    a = np.array([rows[i] for i in ids])
                    np.testing.assert_array_equal(a[:, :3], truth)
                    if method == "A/clamp":
                        raw = records[split, seed, "A/identity"]
                        np.testing.assert_array_less(abs(a[:, 3:]-truth),
                                                     abs(np.array([raw[i][3:] for i in ids])-truth)+1e-7)
                    errors.append(abs(a[:, 3:]-truth).mean(0))
                scores = (np.array(errors)*50/HALF).mean(1)
                maximum = max(maximum, scores.max())
                writer.writerow([split, method, *scores, scores.mean(), scores.std(ddof=1),
                                 *np.mean(errors, axis=0)])
                color = "#778593" if not m else "#137874" if method.startswith("A") else "#8951a3"
                ax.barh(m, scores.mean(), color=color, height=.63)
                ax.scatter(scores, [m]*3, s=15, color="#142432", edgecolors="white", lw=.4)
                ax.text(scores.max()+.6, m, f"{scores.mean():.2f}", va="center", fontsize=9)
            ax.set_title(title, fontsize=12)
            ax.set_yticks(range(len(METHODS)), METHODS)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e3e9ed")
    for ax in axes:
        ax.set_xlim(0, 10*np.ceil((maximum+9)/10))
    axes[0].invert_yaxis()
    fig.suptitle("Средняя абсолютная ошибка, % диапазона", fontsize=16)
    fig.supxlabel("Меньше — лучше    •    Точки показывают три запуска", fontsize=10)
    fig.savefig(out/"overview.png", dpi=170)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
