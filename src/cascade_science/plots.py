"""Figures for the experiment output, using the non-interactive Agg backend."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .experiment import BIAS, NU


def _figure(size):
    figure = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def plot_fits(maps, fits, output):
    fig = _figure((10.5, 9.5))
    axes = fig.subplots(4, 3, sharex=True, sharey=True)
    keys = ("low_both", "low_electron", "low_hole", "high_hole")
    labels = ("Low · обе стороны", "Low · электроны", "Low · дырки", "High · дырки")
    vmin, vmax = np.nanquantile(maps["low_both"][0], [.01, .99])
    limit = np.nanquantile(np.abs(np.concatenate([
        (maps[key][0] - maps[key][1])[maps[key][2]] for key in keys])), .98)
    for i, (key, label) in enumerate(zip(keys, labels)):
        y, pred, mask = maps[key]
        for j, (title, value) in enumerate(zip(("Эксперимент", "Расчёт", "Остаток"), (y, pred, y - pred))):
            ax = axes[i, j]
            view = ax.pcolormesh(NU, BIAS, np.where(mask, value, np.nan).T, shading="nearest",
                                 cmap="RdBu_r" if j == 2 else "viridis",
                                 vmin=-limit if j == 2 else vmin,
                                 vmax=limit if j == 2 else vmax, rasterized=True)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f"{label}\nСмещение, мВ")
            if i == len(keys) - 1:
                ax.set_xlabel("Номинальное заполнение ν")
            if j == 1:
                f = fits[key]
                ax.text(0.02, 0.97, f"θ={f['theta']:.2f}°  ε={f['eps']:g}  "
                        f"w₀/w₁={f['w0w1']:.1f}\nRMSE {f['rmse']:.2f} нСм",
                        transform=ax.transAxes, va="top", fontsize=8,
                        bbox={"boxstyle": "square,pad=0.2", "fc": "white", "alpha": .85, "ec": "none"})
            if i == 0 and j == 1:
                signal = view
    fig.colorbar(signal, ax=axes[:, :2], location="bottom", aspect=40,
                 label="dI/dV, нСм", extend="both")
    fig.colorbar(view, ax=axes[:, 2], location="bottom", aspect=20,
                 label="Эксп. − расчёт, нСм", extend="both")
    fig.suptitle("Wong et al. · устройство A, Fig. 1c")
    fig.savefig(output, dpi=180)


def plot_pseudo(pseudo, output):
    fig = _figure((9.2, 4.2))
    axes = fig.subplots(1, 2, sharey=True)
    names = ["Полная тройка", "θ", "ε", "w₀/w₁"]
    metrics = ["exact", "theta_exact", "eps_exact", "w0w1_exact"]
    x = np.arange(len(names))
    for ax, level, title in zip(axes, ("mild", "strong"), ("Умеренные искажения", "Сильные искажения")):
        for position, mode, label, color in [(-.22, "nominal_all", "Фикс. калибровка", "#9ba4ae"),
                                             (0, "profiled_all", "86 карт", "#235790"),
                                             (.22, "profiled_balanced", "Общая подсетка", "#298879")]:
            values = [100 * pseudo[mode][level][metric] for metric in metrics]
            bars = ax.bar(x + position, values, .21, label=label, color=color)
            ax.bar_label(bars, fmt="%.0f", fontsize=7, padding=2)
        ax.set_title(title)
        ax.set_xticks(x, names)
        ax.set_ylim(0, 110)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Точное восстановление, %")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, fontsize=8, frameon=False)
    fig.savefig(output, dpi=180)
