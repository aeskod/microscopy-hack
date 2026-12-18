"""Write compact Russian result tables from CSV files, without retraining."""
from pathlib import Path
import sys

from scripts.cuda86_train import read


def render(out):
    scores = read(out / "scores_mean.csv")
    differences = read(out / "differences_mean.csv")
    per_seed = read(out / "scores.csv")

    def pair(r, key, digits=2):
        return f"{float(r[key]):.{digits}f} ± {float(r[key+'_sd']):.{digits}f}"

    def triple(r, key):
        return " / ".join(f"{float(r[key+'_'+p]):.{n}f}" for p, n in (("theta", 5), ("eps", 3), ("w0w1", 4)))

    print("# CUDA FP64 и CNN · подробные результаты\n")
    print("Среднее ± выборочное стандартное отклонение по seed 17, 43, 91. "
          "В тройках ошибок порядок θ (°), ε, w₀/w₁. NMAE в процентах полного диапазона. "
          "Exact и near — средние числа попаданий из N. Балл от 0 до 1.\n")
    for split, title in (("orig_common", "Исходные карты на полной общей части"),
                         ("cuda_common", "CUDA на полной общей части"), ("dev", "Вся dev"),
                         ("orig86", "Исходные карты на всех 86 тройках"),
                         ("orig_lost", "Исходные карты, исключённые из строгой пары"),
                         ("dev_common", "Dev на общей части"), ("dev_lost", "Dev вне общей части"),
                         ("joint_ref", "Эталон на пересечении узлов"), ("joint_cuda", "CUDA на пересечении узлов")):
        subset = [r for r in scores if r["split"] == split]
        if not subset:
            continue
        print(f"## {title} · N = {subset[0]['n']}\n")
        print("| Обучение | MAE | RMSE | NMAE | Exact | Near | Балл |")
        print("|---|---|---|---|---|---|---|")
        for r in subset:
            print(f"| {r['model']} | {triple(r,'mae')} | {triple(r,'rmse')} | {pair(r,'nmae')} | "
                  f"{pair(r,'exact',1)} | {pair(r,'near',1)} | {pair(r,'score',4)} |")
        print("\n| Разность | ΔNMAE, п.п. | ΔExact | ΔNear | Δбалл | Изменилось ответов |")
        print("|---|---|---|---|---|---|")
        for r in differences:
            if r["split"] == split:
                print(f"| {r['comparison']} | {pair(r,'nmae')} | {pair(r,'exact',1)} | "
                      f"{pair(r,'near',1)} | {pair(r,'score',4)} | {pair(r,'changed',1)} |")
        print()
    print("## Dev по запускам\n")
    print("| Обучение | Seed | NMAE | Exact | Near | Балл |")
    print("|---|---|---|---|---|---|")
    for r in per_seed:
        if r["split"] == "dev":
            print(f"| {r['model']} | {r['seed']} | {float(r['nmae']):.2f} | {r['exact']} | "
                  f"{r['near']} | {float(r['score']):.4f} |")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
