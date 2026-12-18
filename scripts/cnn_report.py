"""Summarize complete paired Sage runs, averaging metrics across seeds."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from .cnn_bench import CENTER, HALF, KEYS, SEEDS, SMOOTH
else:
    from cnn_bench import CENTER, HALF, KEYS, SEEDS, SMOOTH

METHODS = ["mean", "A/identity", "A/clamp", *["A/"+h for h in SMOOTH],
           *["B/"+h for h in SMOOTH], "B/bce"]
SPLITS = {"new": "Новые искажения", "group": "Отложенные конфигурации", "dev": "Открытая dev"}


def metrics(y, p):
    error = p-y
    edge = np.isclose(abs(y-CENTER), HALF)
    return np.stack([abs(error).mean(0), np.sqrt((error**2).mean(0)),
                     (error*np.sign(CENTER-y)).mean(0),
                     (abs(error)*edge).sum(0)/edge.sum(0),
                     p.std(0)/y.std(0), 100*(abs(p-CENTER) > HALF+1e-8).mean(0)])


def report(out):
    import matplotlib.pyplot as plt

    meta = json.loads((out/"run.json").read_text())
    data = defaultdict(dict)
    times = defaultdict(dict)
    with (out/"pred.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["split"], row["method"], int(row["seed"])
            uid = row["id"]
            if uid in data[key]:
                raise ValueError("Duplicate prediction")
            data[key][uid] = [float(row[prefix+k]) for prefix in ("", "p_") for k in KEYS]
            times[key][row["fold"]] = [float(row[k]) for k in ("train_s", "infer_s")]
    lines = ["# Как выход CNN влияет на восстановление параметров", "",
             f"{meta['gpu']} · PyTorch {meta['torch']} · CUDA {meta['cuda']} · "
             f"генерация {meta['generation_s']:.1f} с · весь запуск {meta['total_s']:.1f} с", "",
             "Среднее ± выборочное стандартное отклонение по трём seed. "
             "Положительное смещение означает сдвиг к центру. Края — минимум и максимум. "
             "Время в секундах за один seed, по пяти фолдам суммарно. Варианты A делят одно обучение. "
             "Для dev и новых искажений показано время одного общего прохода по 1092 картам.",
             "", "Подробности приведены в протоколе docs/cnn_bench_ru.md."]
    for split, title in SPLITS.items():
        ref = data[split, "mean", SEEDS[0]]
        assert len(ref) == (60 if split == "dev" else 1032)
        ids = sorted(ref)
        y = np.array([ref[i][:3] for i in ids])
        fig, axes = plt.subplots(len(METHODS), 3, figsize=(10, 28), layout="constrained",
                                 sharey="col")
        fig.suptitle(title + "  ·  по горизонтали — истина, по вертикали — прогноз", fontsize=15)
        lines.extend(["", "## "+title, "", f"![Истина по горизонтали, прогноз по вертикали]({split}.png)"])
        rows = [[], [], []]
        for m, method in enumerate(METHODS):
            scores, durations = [], []
            for seed in SEEDS:
                key = split, method, seed
                assert data[key].keys() == ref.keys()
                a = np.array([data[key][i] for i in ids])
                np.testing.assert_array_equal(a[:, :3], y)
                scores.append(metrics(y, a[:, 3:]))
                durations.append(np.sum(list(times[key].values()), axis=0))
                for j, ax in enumerate(axes[m]):
                    ax.scatter(y[:, j], a[:, j+3], s=8, alpha=.35 if split == "dev" else .12,
                               color="#007c82")
            for j, ax in enumerate(axes[m]):
                limits = CENTER[j]+HALF[j]*np.array([-1, 1])
                ax.plot(limits, limits, color="#cb572c", lw=1)
                ax.spines[["right", "top"]].set_visible(False)
                ax.grid(alpha=.15)
                ax.set_ylabel(method if j == 0 else "")
                if not m:
                    ax.set_title(["θ, °", "ε", "r"][j])
                values = np.array(scores)[:, :, j]
                fields = [f"{v:.4g} ± {s:.2g}" for v, s in zip(values.mean(0), values.std(0, ddof=1))]
                rows[j].append("| "+" | ".join([method, *fields, *[f"{t:.4g}" for t in
                               np.mean(durations, axis=0)]])+" |")
        fig.savefig(out/f"{split}.png", dpi=145)
        plt.close(fig)
        for name, table in zip(("θ, °", "ε", "r"), rows):
            lines.extend(["", "### "+name, "", "| Метод | MAE | RMSE | К центру | MAE краёв | "
                          "σ прогноза / σ истины | Вне, % | Обучение | Прогноз |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|---:|", *table])
    (out/"report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
