"""Графики для отчёта по средним и выборочным стандартным отклонениям."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

LABELS = {"nearest": "Регрессия → сетка", "argmax": "Классификация", "continuous": "Регрессия"}
COLORS = {"nearest": "#af4709", "argmax": "#046da0", "continuous": "#4f4486"}
SPLITS = {"dev": "Dev · 60 карт", "holdout": "Контроль · 1 032 карты"}
SCORES = {"exact_pct": "Точно, %", "weighted": "Взвешенный балл", "range_mae": "MAE, % диапазона ↓"}


def plot(out, budget):
    with (out / "cnn_scale_summary.csv").open() as file:
        data = list(csv.DictReader(file))
    plt.rcParams.update({"font.size": 10, "text.color": "#20334a", "axes.edgecolor": "#c2ccd6",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#20334a", "xtick.color": "#34445a", "ytick.color": "#34445a"})
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
    for i, (split, title) in enumerate(SPLITS.items()):
        for j, (metric, label) in enumerate(SCORES.items()):
            ax = axes[i, j]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dee5eb", lw=.8)
            ax.set_title(label, loc="left", weight="bold", pad=10, fontsize=12)
            if j == 0:
                ax.set_ylabel(title, weight="bold", labelpad=10)
            modes = ["continuous"] if j == 2 else ["nearest", "argmax"]
            for mode in modes:
                for ix, tag in enumerate("ABC" if budget else ["40 эпох", "1 640 шагов"]):
                    def match(r):
                        if r["mode"] != mode or r["split"] != split:
                            return False
                        if budget:
                            return r["stage"] == tag
                        return r["final"] == "1" if ix == 0 else r["step"] == "1640"

                    rows = list(filter(match, data))
                    if not rows:
                        continue
                    x = np.array([int(r["step"] if budget else r["n"]) for r in rows])
                    y = np.array([float(r[metric]) for r in rows])
                    sd = np.array([float(r[metric+"_sd"]) for r in rows])
                    # Разводим по горизонтали близкие точки при общей шкале.
                    offset = .025*((0 if mode == "nearest" else 1)*2+ix-1.5)
                    if budget:
                        offset = 0
                    top = sd if j == 2 else np.minimum(sd, 100-y)
                    ax.errorbar(x*np.exp(offset), y, yerr=[np.minimum(sd, y), top],
                                color=COLORS[mode], ls=["-", "--", ":"][ix],
                                marker=["o", "s", "^"][ix], ms=4, lw=1.7, capsize=3, elinewidth=.95,
                                label=f"{LABELS[mode]} · {tag}")
            ax.set_xscale("log")
            if budget:
                ax.set_xticks([410, 1640, 16160, 161280])
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", " ")))
            else:
                ax.set_xticks([5160, 51600, 516000], ["A · 5 160", "B · 51 600", "C · 516 000"])
                ax.set_xlim(3400, 780000)
            ax.minorticks_off()
            if j < 2:
                ax.set_ylim(top=101)
                if split == "dev":
                    ax.axhline(100, lw=.8, color="#526878", alpha=.7)
            else:
                ax.set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3 if budget else 4,
               frameon=False, bbox_to_anchor=(.5, .009))
    name = "Число шагов оптимизатора" if budget else "Число обучающих примеров"
    fig.suptitle(name, fontsize=18, weight="bold", x=.065, ha="left", y=.986)
    fig.text(.065, .919, "Среднее ± одно стандартное отклонение по трём seed. "
             "Усы ограничены шкалой. Серая линия на dev — probe. Для MAE взят непрерывный выход.")
    fig.subplots_adjust(top=.84, bottom=.15 if budget else .11, left=.067, right=.976, wspace=.23, hspace=.42)
    fig.savefig(out / ("cnn_scale_steps.png" if budget else "cnn_scale_size.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    for budget in (False, True):
        plot(Path(sys.argv[1]), budget)
