"""Calibrate from the calibration split only and audit the held-out sets."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from cascade_science.history_matching import COARSE, DELTAS, FINE, NOISE, threshold
from science_history_matching import digest, write_rows


def read(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def metrics(scores, ids, truth, limit):
    accepted = scores[:, ids] <= limit
    sizes = accepted.sum(0)
    missed = ~accepted[truth[ids], np.arange(len(ids))]
    return dict(n=len(ids), missed=int(missed.sum()), empty=int((sizes == 0).sum()),
                singleton=int((sizes == 1).sum()), mean=float(sizes.mean()),
                p05=float(np.quantile(sizes, .05)), median=float(np.median(sizes)),
                p95=float(np.quantile(sizes, .95)), maximum=int(sizes.max()))


def calibrate(scores, trials):
    split = np.array([r['split'] for r in trials])
    noise = np.array([float(r['noise']) for r in trials])
    drift = np.array([float(r['drift']) for r in trials])
    truth = np.array([int(r['truth']) for r in trials])
    q, controls, by_model = {}, [], []
    for p, label in enumerate(('fine', 'coarse')):
        values = scores[p]
        true_scores = values[truth, np.arange(len(trials))]
        for s in NOISE:
            cal = (split == 'cal') & (noise == s) & (drift == 0)
            cutoff = threshold(true_scores[cal])
            q[label, s] = cutoff
            for actual, added in [(a, 0.) for a in NOISE] + [(.5, 2.5)]:
                ids = np.flatnonzero((split == 'test') & (noise == actual) & (drift == added))
                for d in DELTAS:
                    controls.append(dict(partition=label, assumed_noise=s, q=cutoff,
                                         actual_noise=actual, added_drift=added, delta=d,
                                         **metrics(values, ids, truth, cutoff + d)))
                if actual == s and not added:
                    for i in range(values.shape[0]):
                        sub = ids[truth[ids] == i]
                        by_model.append(dict(partition=label, noise=s, truth=i,
                                             **metrics(values, sub, truth, cutoff)))
    return q, controls, by_model


def analyze(path, output):
    run = json.loads((path / 'run.json').read_text())
    library = read(path / 'library.csv')
    trials = read(path / 'trials.csv')
    scores = np.load(path / 'scores.npy', allow_pickle=False)
    partial = np.load(path / 'partial.npy', allow_pickle=False)
    if (scores.shape != (2, 86, len(trials)) or not np.isfinite(scores).all()
            or not (scores <= partial).all() or len(library) != 86):
        raise ValueError('Invalid score array or incomplete search')
    q, controls, per_truth = calibrate(scores, trials)
    half, _, _ = calibrate(partial, trials)
    write_rows(output / 'control.csv', controls)
    write_rows(output / 'per_truth.csv', per_truth)
    with np.load(path / 'observed.npz', allow_pickle=False) as f:
        real = dict(f)
    benchmark = np.array([float(r['theta']) == 1.06 for r in library])
    n = np.arange(len(library))
    table = [dict(row) for row in library]
    sensitivity, influence = [], []
    for key, names in [('fine', FINE), ('coarse', COARSE)]:
        losses = real[key]
        idx = losses.max(2).argmin(0)
        err = losses[idx, n]
        best = err.max(1)
        sub_best = losses[:run['partial_settings']].max(2).min(0)
        for i, row in enumerate(table):
            row[key] = best[i]
            row[key + '_setting'] = idx[i]
            row[key + '_partial'] = sub_best[i]
            row.update(dict(zip(names, err[i])))
            for s in NOISE:
                row[f'{key}_delta_min_{s}'] = max(best[i] - q[key, s], 0)
            if key == 'fine':
                row['gain'] = real['gain'][idx[i], i, 0]
                row['offset'] = real['offset'][idx[i], i, 0]
                row['binding'] = '|'.join(r for r, e in zip(names, err[i]) if best[i] - e < 1e-6)
                for j, r in enumerate(names):
                    row['alone_' + r] = real['local'][:, i, j].min()
                    row['omit_' + r] = real['omit'][:, i, j].min()
        for s in NOISE:
            for d in DELTAS:
                limit = q[key, s] + d
                keep = best <= limit
                sub = sub_best <= half[key, s] + d
                sensitivity.append(dict(partition=key, noise=s, q=q[key, s], delta=d,
                                        limit=limit, remaining=keep.sum(), at106=(keep & benchmark).sum(),
                                        partial_q=half[key, s], partial_count=sub.sum(),
                                        partial_changed=np.sum(sub != keep)))
                if key == 'fine':
                    for j, r in enumerate(names):
                        single = real['local'][:, :, j].min(0)
                        omit = real['omit'][:, :, j].min(0)
                        influence.append(dict(region=r, noise=s, delta=d, limit=limit,
                                              best_alone=single.min(), alone_excludes=(single > limit).sum(),
                                              omit_best=omit.min(), rescued=((omit <= limit) & ~keep).sum(),
                                              binding=(best - err[:, j] < 1e-6).sum()))
    table.sort(key=lambda row: row['fine'])
    write_rows(output / 'candidates.csv', table)
    write_rows(output / 'sensitivity.csv', sensitivity)
    write_rows(output / 'regions.csv', influence)
    plot(table, q, output)
    print('Best', table[0]['name'], table[0]['fine'])
    print('Calibration', q)
    print('Reproduction', matplotlib.__version__, digest(Path(__file__)))


def plot(table, q, out):
    def col(key):
        return np.array([float(r[key]) for r in table])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout='constrained',
                             gridspec_kw={'width_ratios': [1.35, 1]})
    ink, blue, red = '#173344', '#186790', '#ba4524'
    ax = axes[0]
    for p, label, color in [('fine', '9 областей', blue), ('coarse', '3 области', '#677682')]:
        d = np.sort(col(p) - q[p, .5])
        ax.step(np.r_[0, d, 10], np.r_[0, np.arange(1, 87), 86], where='post',
                lw=2.3, label=label, color=color)
        ax.scatter(DELTAS, [(d <= v).sum() for v in DELTAS], s=26, color=color, zorder=4)
    fixed = col('theta') == 1.06
    d = np.sort(col('fine')[fixed] - q['fine', .5])
    ax.step(np.r_[0, d, 10], np.r_[0, np.arange(1, len(d)+1), len(d)], where='post',
            lw=2.1, color=red, label='9 областей, только 1,06°')
    ax.set(xlim=(-.12, 10.15), ylim=(-2, 90), yticks=[0, 20, 40, 60, 86],
           xlabel='Допуск на расхождение модели, нСм', ylabel='Число совместимых троек')
    ax.set_title('Какие тройки остаются', loc='left', weight='bold', color=ink)
    ax.legend(loc='upper left', frameon=False)
    ax.grid(axis='y', alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
    ax = axes[1]
    matrix = np.array([table[0][r] for r in FINE]).reshape(3, 3)
    ax.imshow(matrix, cmap='Blues', vmin=0, vmax=matrix.max()*1.08, aspect='auto')
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f'{value:.2f}'.replace('.', ','), ha='center', va='center', fontsize=15,
                weight='bold', color='white' if value > .55 * matrix.max() else ink)
    ax.set(xticks=range(3), xticklabels=['−36…−11', '−10…10', '11…36'],
           yticks=range(3), yticklabels=['−3,3…−1,1', '−1…1', '1,1…3,3'],
           xlabel='Смещение, мВ', ylabel='Заполнение ν')
    row = table[0]
    desc = f"{row['theta']}°   ε = {row['eps']}   w₀/w₁ = {row['w0w1']}".replace('.', ',')
    ax.set_title('RMSE по областям, нСм\n' + desc, loc='left', color=ink, weight='bold')
    fig.suptitle('Wong 2020 · Fig. 1c low · устройство A     |     Сценарий шума 0,5 нСм',
                 fontsize=15, color=ink, weight='bold')
    fig.savefig(out / 'history_matching.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    out = args.path / 'report'
    out.mkdir(exist_ok=False)
    analyze(args.path, out)
