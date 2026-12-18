"""Plot held-out spectral predictions for Wong 2020 Fig. 1c low."""

import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator
import matplotlib.patheffects as path_effects
import numpy as np


INK = "#172b3d"
MUTED = "#41576c"
IPT = "#4c6391"
BASELINE = "#788394"
CURRENT = "#00796e"
CUBIC = "degree_3"

MODELS = (
    ("raw", "IPT, общий масштаб и фон", IPT),
    ("set100", "IPT, нормировка −100 мВ", IPT),
    ("set75", "IPT, нормировка −75 мВ", IPT),
    (CUBIC, "Кубическая по ν", BASELINE),
    ("gate2_pos", "Квадратичная по ν + I₊", CURRENT),
    ("pos", "Наклон тока I₊", CURRENT),
    ("neg", "Наклон тока I₋", CURRENT),
    ("pos_ipt", "Наклон тока I₊ и IPT", CURRENT),
)


def decimal(value, digits):
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def load_residuals(run):
    with np.load(run / "predictions.npz", allow_pickle=False) as data:
        nu = data["nu"]
        bias = data["bias"]
        observed = data["observed"]
        grid_shape = (nu.size, bias.size)
        residuals = {}
        for key, _, _ in MODELS:
            if key == CUBIC:
                continue
            predicted = data[key]
            if predicted.shape != grid_shape or observed.shape != grid_shape:
                raise ValueError(f"Expected (ν, V) arrays with shape {grid_shape} for observed and {key}")
            residual = observed - predicted
            if not np.isfinite(residual).all():
                raise ValueError(f"Non-finite residuals for {key}")
            residuals[key] = residual
    return nu, bias, residuals


def style_ticks(ax):
    ax.tick_params(axis="both", length=0, pad=6, labelsize=10, colors=MUTED)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)


def plot_errors(ax, scores):
    errors = [scores[key] for key, _, _ in MODELS]
    limit = max(errors) or 1.0
    rows = np.arange(len(MODELS))
    style_ticks(ax)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dbe3eb", linewidth=0.8)
    ax.barh(rows, errors, height=0.56, color=[color for _, _, color in MODELS])
    ax.set_yticks(rows, [label for _, label, _ in MODELS], color=INK)
    ax.set(xlim=(0, 1.16 * limit), ylim=(len(rows) - 0.5, -0.5))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
    ax.set_xlabel("RMSE, нСм", color=INK, labelpad=8)
    for row, error in zip(rows, errors):
        ax.text(error + 0.024 * limit, row, decimal(error, 3),
                va="center", fontsize=10, color=INK, weight="bold")


def plot_residual(ax, nu, bias, residual, bound, title, color):
    image = ax.pcolormesh(nu, bias, residual.T, shading="nearest",
                          cmap="RdBu_r", vmin=-bound, vmax=bound)
    style_ticks(ax)
    ax.set_xticks([-3, 0, 3], ["−3", "0", "+3"])
    ax.set_yticks([-36, -18, 0, 18, 36], ["−36", "−18", "0", "+18", "+36"])
    ax.set_xlabel("Заполнение ν", color=INK, labelpad=6)
    ax.set_title(title, loc="left", fontsize=12, color=color, weight="bold", pad=9)
    outline = Rectangle((-3.3, 11), 2.2, 25, facecolor="none", edgecolor=INK,
                        linewidth=1.0, linestyle=(0, (3, 2)))
    outline.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])
    ax.add_patch(outline)
    return image


def plot(run):
    nu, bias, residuals = load_residuals(run)
    controls = json.loads((run / "controls.json").read_text())
    scores = {key: np.sqrt(np.mean(residual ** 2)) for key, residual in residuals.items()}
    scores[CUBIC] = controls["trends"][CUBIC]["rmse"]
    residual_max = max(np.max(abs(residuals[key])) for key in ("raw", "pos"))
    bound = np.ceil(residual_max) or 1.0

    fig = Figure(figsize=(13.6, 6.2), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.045, 0.909, "Прогнозы dI/dV для спектров Wong", color=INK,
             fontsize=24, weight="bold")
    fig.text(0.045, 0.856, "Wong 2020 · Fig. 1c low · устройство A · ±36 мВ · |ν| ≤ 3,3",
             fontsize=12, color=MUTED)
    fig.text(0.045, 0.758, "Ошибка на отложенных спектрах",
             fontsize=15, color=INK, weight="bold")
    fig.text(0.580, 0.758, "Остатки на отложенных спектрах",
             fontsize=15, color=INK, weight="bold")

    plot_errors(fig.add_axes((0.202, 0.235, 0.307, 0.475)), scores)
    raw = fig.add_axes((0.580, 0.292, 0.171, 0.397))
    positive = fig.add_axes((0.777, 0.292, 0.171, 0.397), sharey=raw)
    plot_residual(raw, nu, bias, residuals["raw"], bound, "IPT", IPT)
    image = plot_residual(positive, nu, bias, residuals["pos"], bound, "Наклон тока I₊", CURRENT)
    raw.set_ylabel("Смещение V, мВ", color=INK, labelpad=7)
    positive.tick_params(labelleft=False)

    scale = fig.colorbar(image, cax=fig.add_axes((0.616, 0.181, 0.296, 0.018)),
                         orientation="horizontal", ticks=[-bound, 0, bound])
    scale.set_ticklabels([f"−{bound:g}", "0", f"+{bound:g}"])
    scale.outline.set_visible(False)
    scale.ax.tick_params(length=0, labelsize=9, colors=MUTED, pad=3)
    scale.set_label("Измерение минус прогноз, нСм", color=INK, fontsize=10, labelpad=3)

    fig.text(0.045, 0.086,
             "I₊ и I₋ используют дополнительный канал тока I.\n"
             "Окна для наклона I(V) составляют +45…+70 и −70…−45 мВ соответственно.",
             fontsize=10, color=MUTED, linespacing=1.45, va="top")
    fig.text(0.580, 0.086, "Контур H+  ·  −3,3 ≤ ν ≤ −1,1  ·  +11 ≤ V ≤ +36 мВ",
             fontsize=10, color=MUTED, va="top")
    fig.savefig(run / "cause.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, metavar="RUN_DIR",
                        help="directory containing predictions.npz and controls.json")
    plot(parser.parse_args().run)


if __name__ == "__main__":
    main()
