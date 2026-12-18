"""Inspect fixed Wong results across the full calibration grid and plot raw cuts."""

import argparse
import csv
import json
from pathlib import Path
import sys

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cascade_science.experiment import BIAS, NU
from cascade_science.peak_tracks import Settings, analyze
from science_peak_tracks import comparisons, write_csv


def plot_cuts(path, maps, voltage):
    fig = Figure(figsize=(11, 7.9))
    FigureCanvasAgg(fig)
    fig.subplots_adjust(top=0.84, bottom=0.09, left=0.08, right=0.965, hspace=0.48, wspace=0.2)
    fig.text(0.08, 0.945, "Wong 2020   /   Устройство A   /   Fig. 1c", color="#405166", size=12)
    fig.text(0.08, 0.895, "Два пика в центре и две смены максимума у края",
             color="#122d42", size=18, weight="bold")
    panels = (("low", -1.8, "low  ·  пики меняются высотой"),
              ("high", -1.8, "high  ·  правый пик остаётся выше"),
              ("low", 0.8, "low  ·  при ±45 мВ сдвиг всего 5 мВ"),
              ("low", 1.9, "low  ·  при ±45 мВ оба максимума на краю"))
    for k, (ax, (panel, nu, title)) in enumerate(zip(fig.subplots(2, 2).flat, panels)):
        top = k < 2
        limits = (-7, 24) if top else (-45, 14)
        ax.set_xlim(*limits)
        if not top:
            ax.axvspan(-45, -36, color="#e4eaf1")
            ax.axvline(-36, ls="--", lw=1, color="#4a5b6e")
            ax.set_xticks([-45, -36, -25, -15, -5, 5, 14])
        else:
            ax.set_ylim(4.6, 14.5)
        j = np.flatnonzero(NU == nu)[0]
        for i, color in zip((j, j + 1), ("#17679b", "#be4b1f")):
            y = maps[panel][i]
            text = f"ν = {NU[i]:+.1f}".replace(".", ",").replace("-", "−")
            ax.plot(voltage, y, color=color, lw=2, label=text)
            peak = np.argmax(np.where(abs(voltage) <= 36, y, -np.inf))
            ax.plot(voltage[peak], y[peak], "o", color=color, ms=8, mec="white")
            if top:
                p = find_peaks(y)[0]
                for lo, hi in ((-4, 5), (12, 22)):
                    m = max((a for a in p if lo <= voltage[a] <= hi), key=y.__getitem__)
                    if m != peak:
                        ax.plot(voltage[m], y[m], "o", mfc="white", mec=color, mew=1.6, ms=6)
            else:
                m = np.argmax(np.where(abs(voltage) <= 45, y, -np.inf))
                ax.plot(voltage[m], y[m], "D", ms=7, color=color, mec="white", clip_on=False)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#d9e1e5", alpha=0.7)
        ax.set_title(title, loc="left", color="#15354a", size=11, pad=10, weight="bold")
        ax.set_xlabel("Смещение, мВ")
        if k % 2 == 0:
            ax.set_ylabel("dI/dV, нСм")
        ax.legend(frameon=False, loc="upper left" if top else "lower left", fontsize=9,
                  ncol=2 if top else 1, bbox_to_anchor=(0, 1) if top else (0.17, 0))
    fig.text(0.08, 0.017, "●  Максимум в ±36 мВ      ○  Второй пик в выделенной области"
             "      ◆  Максимум в ±45 мВ      Серым показано расширение окна", size=10)
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    results = run / "audit"
    results.mkdir(exist_ok=False)
    calibration = json.loads((run / "calibration.json").read_text())
    with (run / "flags.csv").open() as stream:
        flags = list(csv.DictReader(stream))
    for row in flags:
        row["index"] = int(row["index"])
        for method in ("local", "scale"):
            row[method + "_review"] = "jump" if row[method] not in ("exchange", "quiet") else "quiet"
    write_csv(results / "review_matches.csv", comparisons(flags, ("local_review", "scale_review")))
    with np.load(run / "spectra.npz", allow_pickle=False) as data:
        voltage = data["bias"]
        maps = {p: data[p] for p in ("low", "high")}
        plot_cuts(results / "wong.png", maps, voltage)
        samples = {p: y[:, abs(voltage) <= 36] for p, y in maps.items()}
        samples["prediction"] = data["prediction"]
    sweep, peaks = [], []
    for panel, y in samples.items():
        for key in calibration["search"]:
            if key == "argmax":
                continue
            method, prominence, radius = key.split("_")
            settings = Settings(float(prominence), int(radius), method == "scale")
            rows, _, _ = analyze(y, settings)
            for r in rows:
                if r.candidate:
                    sweep.append(dict(panel=panel, nu_left=NU[r.index], method=method,
                                      prominence=prominence, radius=radius, label=r.label))
        for i, row in enumerate(y):
            indices, props = find_peaks(row, prominence=0)
            for j, prom in zip(indices, props["prominences"]):
                peaks.append(dict(panel=panel, nu=NU[i], bias_mv=BIAS[j], didv_ns=row[j],
                                  prominence_ns=prom, fraction=prom / np.ptp(row)))
    write_csv(results / "sweep.csv", sweep)
    write_csv(results / "peaks.csv", peaks)


if __name__ == "__main__":
    main()
