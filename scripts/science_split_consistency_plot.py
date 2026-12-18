"""Plot absolute errors, null tails and independent detection rates."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def decimal(number, digits):
    return f"{number:.{digits}f}".replace(".", ",")


def plot(base):
    report = json.loads((base / "summary.json").read_text())
    count = 2 + 2**report["power"]
    key = f"full_{count}"
    main = report["results"][key]
    delta = main["wong"]["delta"]
    with (base / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    values = np.genfromtxt(base / f"{key}.csv", names=True, delimiter=",")
    np.testing.assert_array_equal(values["id"], [int(r["id"]) for r in rows])
    levels = [("mild", "Умеренные", "#00786F"), ("strong", "Сильные", "#4059A6")]
    ink, red = "#192D40", "#B8411E"
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "text.color": ink, "xtick.color": ink, "ytick.color": ink,
                         "axes.labelcolor": ink, "xtick.major.size": 0, "ytick.major.size": 0})
    fig = plt.figure(figsize=(13, 7.8))
    fig.text(.055, .93, "Разделение сторон мало меняет ошибку на Wong", fontsize=21, weight="bold")
    fig.text(.055, .882, f"Устройство A  ·  Fig. 1c low  ·  0,3 ≤ |ν| ≤ 3,3  ·  |$V_b$| ≤ 36 мВ  ·  "
             f"{count} калибровок  ·  86 троек", fontsize=12)
    top = fig.add_axes([.17, .64, .76, .15])
    tail = fig.add_axes([.09, .165, .36, .33])
    bars = fig.add_axes([.63, .165, .29, .33])
    for ax in (top, bars):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E1E7EB")
    top.set_title("Ошибка после разделения", loc="left", weight="bold", pad=10)
    top.text(1, 1.12, "Диапазон и медиана на картах для калибровки порога",
             transform=top.transAxes, ha="right", fontsize=10)
    top.set(xlim=(0, 1), ylim=(-.5, 2.5), yticks=[2, 1, 0],
            yticklabels=["Умеренные", "Сильные", "Wong"],
            xticks=np.arange(6)/5, xticklabels=["0", "0,2", "0,4", "0,6", "0,8", "1"])
    obs = main["wong"]["split"]["error"]
    top.scatter(obs, 0, color=red, s=65, marker="D")
    top.text(obs-.02, 0, decimal(obs, 4), ha="right", va="center", color=red, weight="bold")
    tail.set_title("Как часто выигрыш не меньше Δ?", loc="left", weight="bold", pad=16)
    tail.set_xscale("log")
    tail.set(xlim=(1e-5, .2), ylim=(-1, 70), yticks=np.arange(0, 61, 15),
             yticklabels=[f"{v}%" for v in range(0, 61, 15)],
             xticks=[1e-5, 1e-4, .001, .01, .1],
             xticklabels=["0,00001", "0,0001", "0,001", "0,01", "0,1"],
             xlabel="Выигрыш Δ на карте с общей тройкой")
    tail.minorticks_off()
    tail.grid(axis="y", color="#E1E7EB")
    tail.axvline(delta, color=red, ls="--", lw=1.6)
    tail.text(delta*1.2, 63, f"Wong  {decimal(delta, 5)}", color=red, weight="bold")
    bars.set_title("Срабатывания на новых картах", loc="left", weight="bold", pad=16)
    bars.set(xlim=(0, 103), ylim=(-.5, 4.5), yticks=range(5),
             yticklabels=["|Δ(w₀/w₁)| = 0,2", "|Δ(w₀/w₁)| = 0,1", "|Δε| = 2",
                          "|Δθ| = 0,02°", "Ложная тревога"],
             xticks=[0, 25, 50, 75, 100], xticklabels=["0", "25", "50", "75", "100%"],
             xlabel="Доля карт выше порога своего режима")
    for j, (level, label, color) in enumerate(levels):
        mask = [r["level"] == level and r["group"] == "calibrate" for r in rows]
        err = values["split_error"][mask]
        top.plot([err.min(), err.max()], [2-j]*2, color=color, lw=4, solid_capstyle="round")
        top.scatter(np.median(err), 2-j, color=color, s=80)
        top.text(err.max()+.015, 2-j, f"макс. {decimal(err.max(), 3)}", color=color, va="center")
        null = np.sort(values["delta"][mask])
        xs = np.r_[1e-5, null[null > 1e-5], .2]
        tail.step(xs, 100*(1-np.searchsorted(null, xs)/len(null)), where="pre", color=color,
                  label=label + " искажения", lw=2.3)
        stats = main["controls"][level]
        freq = 100*stats["at_least_wong"]/len(null)
        tail.scatter(delta, freq, color=color, zorder=4)
        tail.text(delta*.8, freq+4, f"{decimal(freq, 1)}%", color=color, ha="right", weight="bold")
        for k, group in enumerate(("wide", "ratio", "eps", "theta", "validate")):
            row = stats["groups"][group]
            pct = 100*row["alarms"]/row["n"]
            y = k + (.18 if j == 0 else -.18)
            bars.barh(y, pct, height=.29, color=color)
            bars.text(pct+1.6, y, decimal(pct, 1), color=color, va="center", fontsize=10)
    fig.legend(*tail.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.045, .012),
               ncol=2, frameon=False)
    fig.text(.96, .042, "Частоты относятся к симуляциям. Уровни искажений заданы вручную.",
             ha="right", fontsize=10)
    fig.savefig(base / "consistency.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    plot(parser.parse_args().base)
