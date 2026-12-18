"""Графики по таблицам полных конкурсов, без пересчёта прогнозов."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from contest100_cpu import OUT

DEST = OUT/"all_500"
COLORS = ["#176c91","#ce5928"]
LABELS = ["Точная тройка", "В допуске"]
SHORT = {"probe":"Probe", "hybrid":"Гибрид", "ensemble":"6 сетей",
         **{f"{h}{s}": f"{name} · {s}" for h,name in (("ce","Класс"),("bce","Регрессия"))
            for s in (17,43,91)}}


def read_csv(name):
    with (DEST/f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def plot():
    rows = read_csv("summary")
    trials = read_csv("contests")
    names = [SHORT[r["method"]] for r in rows]
    plt.rcParams.update({"font.size":11, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False,"axes.axisbelow":True,"axes.titlepad":15,
                         "text.color":"#1c3240","axes.labelcolor":"#1c3240"})
    fig, axes = plt.subplots(1,2,figsize=(13,6.5),layout="constrained")
    fig.suptitle("500 конкурсов по 240 карт   /   Доля идеальных конкурсов",fontsize=17,weight="bold")
    y = np.arange(len(rows))
    for j,metric in enumerate(("exact","near")):
        ax = axes[j]
        p = np.array([int(r[metric+"_perfect"]) for r in rows])/5
        lo,hi = [100*np.array([float(r[metric+"_"+k]) for r in rows]) for k in ("lo","hi")]
        ax.errorbar(p,y,xerr=np.maximum(0,[p-lo,hi-p]),fmt="o",color=COLORS[j],capsize=4)
        ax.set(yticks=y,yticklabels=names,xlim=(-3,119),xticks=range(0,101,20))
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.25)
        for i,k in enumerate(p):
            ax.text(117,i,f"{int(round(k*5))}/500",ha="right",va="center",fontsize=10)
        ax.set_title(LABELS[j]+" на всех 240 картах",loc="left",weight="bold")
        ax.set_xlabel("Доля, %   ·   95%-й интервал Клоппера — Пирсона")
    fig.savefig(OUT/"contest100_success.png",dpi=155)
    plt.close(fig)
    fig, axs = plt.subplots(3,3,figsize=(13,9),layout="constrained")
    fig.suptitle("Сколько ошибок приходилось на один конкурс",fontsize=17,weight="bold")
    for ax,r in zip(axs.flat,rows,strict=True):
        data = [t for t in trials if t["method"]==r["method"]]
        for j,k in enumerate(("exact","near")):
            x = np.sort([int(t[k+"_errors"]) for t in data])
            ax.step(np.arange(1,501),x,color=COLORS[j],label=LABELS[j],where="mid",
                    linestyle="--" if j else "-",linewidth=2)
        ax.set_title(SHORT[r["method"]],loc="left",weight="bold")
        ax.set(xlim=(1,500),ylim=(0,max(1, int(r["exact_max"]))*1.1),xticks=[1,250,500])
        ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=4))
        ax.grid(alpha=.25)
    axs[0,0].legend(frameon=False,loc="upper left")
    fig.supxlabel("Конкурсы отсортированы по числу ошибок отдельно для каждой линии")
    fig.supylabel("Ошибок из 240   ·   масштабы панелей различаются")
    fig.savefig(OUT/"contest100_errors.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    plot()
