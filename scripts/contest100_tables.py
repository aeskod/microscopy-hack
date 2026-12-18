"""Таблицы для отчёта и общая выгрузка с прогнозами по индексу theory_index."""
import csv
import json
import numpy as np
from contest100_cpu import OUT, read
from contest100_predict import GRID
from contest100_plot import SHORT
from cnn_scale_data import require


def data(n, name):
    with (OUT/f"all_{n}"/f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def fmt(value, digits=2, scale=1):
    return f"{float(value)*scale:.{digits}f}".replace(".",",")


def md(title, header, rows):
    return "\n".join([title, "", "| "+" | ".join(header)+" |", "|---"+"|---:"*(len(header)-1)+"|",
                      *["| "+" | ".join(map(str,r))+" |" for r in rows], ""])


def report():
    sections = []
    for n in [500,100]:
        rows = data(n,"summary")
        sections.append(md(f"### Результаты на {n} конкурсах",
            ["Метод", "240 exact", "240 near", "Точно, %", "В допуске, %", "Средний балл", "Худший балл"],
            [[SHORT[r["method"]], r["exact_perfect"], r["near_perfect"], fmt(r["exact_rate"],4,100),
              fmt(r["near_rate"],4,100),fmt(r["mean"],4),fmt(r["worst"],4)] for r in rows]))
        if n==500:
            sections.append(md("### Вероятность идеального конкурса, %",
                ["Метод", "95% ДИ exact", "Нижняя 95% exact", "95% ДИ near", "Нижняя 95% near"],
                [[SHORT[r["method"]]]+ [v for m in ("exact","near") for v in
                ("–".join(fmt(r[m+k],2,100) for k in ("_lo","_hi")),fmt(r[m+"_lower95"],2,100))]
                 for r in rows]))
    rows = data(500,"summary")
    groups = data(500,"groups")
    def errors(r):
        return r["exact_errors"]+" / "+r["near_errors"]
    g = {(r["method"],r["group"]):errors(r) for r in groups}
    levels = ["easy","medium","hard","miscalibrated","mixed","noisy-tip","warm-broad"]
    sections.append(md("### Число ошибок exact / near",
        ["Метод","Всего"]+levels,[[SHORT[r["method"]],errors(r)]+
        [g[r["method"],l] for l in levels] for r in rows]))
    overlap = data(500,"overlap")
    sections.append(md("### Совпадение ошибок с probe на 120 000 картах",
        ["Второй метод", "Оба промахнулись по exact", "Только probe", "Только второй", "Одинаковый неверный ответ"],
        [[SHORT[r["b"]], r["both"],r["a_only"],r["b_only"],r["same_wrong"]]
         for r in overlap if r["a"]=="probe" and r["metric"]=="exact"]))
    sections.append(md("### Распределение числа ошибок по конкурсам",
        ["Метод","Среднее exact","Максимум exact","Среднее near","Максимум near","Тройка θ / ε / r с наибольшим числом ошибок","Промахов / карт"],
        [triple_row(r,groups) for r in rows]))
    return "\n".join(sections)


def triple_row(r,groups):
    from contest100_cpu import NAMES
    item = max((g for g in groups if g["kind"]=="triple" and g["method"]==r["method"]),
               key=lambda g:int(g["exact_errors"]))
    label = " / ".join(fmt(x, d) for x,d in zip(GRID[NAMES.index(item["group"])],(2,0,1)))
    return [SHORT[r["method"]],fmt(r["exact_avg"],3),r["exact_max"],fmt(r["near_avg"],3),
            r["near_max"],label, item["exact_errors"]+" / "+item["n"]]


def predictions():
    plan = json.loads((OUT/"plan500.json").read_text())
    rows = [r for c in plan["contests"] for r in c["rows"]]
    probe = np.asarray(read("probe",500))
    with np.load(OUT/"predictions.npz",allow_pickle=False) as f:
        arr = np.stack([f[k] for k in f.files],axis=1)
        require(arr.shape == (120000,9),"data size")
        with (OUT/"predictions.csv").open("w",newline="") as handle:
            w = csv.writer(handle)
            w.writerow(["contest","position","id","level","profile","truth","seed",*f.files,
                        "runner","score1","score2"])
            for i, (pid,*row) in enumerate(rows):
                w.writerow([i//240+1,i%240+1,f"pe_{pid:04d}",*row,*arr[i],int(probe[i,2]),*probe[i,3:]])
    with (OUT/"grid.csv").open("w",newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["index","name","theta","eps","w0w1"])
        for i,name in enumerate(plan["names"]):
            w.writerow([i,name,*GRID[i]])


if __name__=="__main__":
    predictions()
    (OUT/"tables.md").write_text(report())
