"""Verify saved fits in pixel space and resample calibration within each truth."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import numpy as np

from cascade_science.fit import wong_on_grid
from cascade_science.forward import Nuisance, load_theory, render
from cascade_science.history_matching import BIAS, FINE, NU, regions, threshold
from science_history_matching import digest


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def audit(path):
    root = Path(os.environ['CASCADE_HUNTERS_DATA'])
    repo = Path(__file__).resolve().parents[1]
    run = json.loads((path / 'run.json').read_text())
    for base, files in [(root, run['inputs']), (repo, run['code'])]:
        for name, sha in files.items():
            if digest(base / name) != sha:
                raise ValueError(f'Unexpected SHA256 for {name}')
    theory = load_theory(root)
    with np.load(root / 'experiment/wong2020/fig1c_low_res.npz', allow_pickle=False) as source:
        y = wong_on_grid(source, NU, BIAS)['didv']
    instruments = read(path / 'instruments.csv')
    table = sorted(read(path / 'report/candidates.csv'), key=lambda r: int(r['index']))
    masks = regions()
    diffs, signed = [], []
    for i, row in enumerate(table):
        if row['name'] != theory.points[i].name:
            raise ValueError('Library order mismatch')
        h = instruments[int(row['fine_setting'])]
        setting = Nuisance(**{k: float(v) for k, v in h.items() if k != 'index'})
        x = render(theory, NU, BIAS, setting, model=i)[0].astype(float)
        residual = y - (float(row['gain']) * x + float(row['offset']))
        signed.append([float(residual[m].mean()) for m in masks])
        for r, mask in zip(FINE, masks):
            diffs.append(abs(float(row[r]) - np.sqrt(np.mean(residual[mask]**2))))
    if len(diffs) != 86 * 9 or max(diffs) > 1e-5:
        raise ValueError(f'Pixel-space verification failed, max error {max(diffs)}')
    scores = np.load(path / 'scores.npy', allow_pickle=False)[0]
    trials = read(path / 'trials.csv')
    cal = np.full((86, run['cal']), np.nan)
    test = np.full((86, run['test']), np.nan)
    for j, row in enumerate(trials):
        if float(row['noise']) == .5 and float(row['drift']) == 0:
            a = cal if row['split'] == 'cal' else test
            i = int(row['truth'])
            a[i, int(row['repeat'])] = scores[i, j]
    if not np.isfinite(test).all():
        raise ValueError('Incomplete controls')
    q = threshold(cal.ravel())
    real = np.array([float(row['fine']) for row in table])
    fixed = np.array([float(row['theta']) == 1.06 for row in table])
    rng = np.random.default_rng(run['seed'] + 2)
    boot = np.array([threshold(np.take_along_axis(
        cal, rng.integers(run['cal'], size=cal.shape), axis=1).ravel()) for _ in range(2000)])
    sets = (real <= boot[:, None] + 5)
    return dict(inputs=len(run['inputs']), code=len(run['code']), pixels_checked=len(diffs),
                max_rmse_difference=float(max(diffs)), mean_residual_best=dict(zip(FINE, signed[real.argmin()])),
                mean_residual_best106=dict(zip(FINE, signed[np.where(fixed, real, np.inf).argmin()])),
                zero_gain=sum(float(row['gain']) < 1e-6 for row in table),
                q=q, test_misses_106=int(np.sum(test[fixed] > q)), test_n_106=int(test[fixed].size),
                missed_histogram=dict(Counter(map(int, (test > q).sum(1)))),
                bootstrap_seed=run['seed'] + 2, resamples=len(boot),
                q_percentiles=np.percentile(boot, [2.5, 50, 97.5]).tolist(),
                count_percentiles=np.percentile(sets.sum(1), [2.5, 50, 97.5]).tolist(),
                includes_106=int(np.any(sets[:, fixed], axis=1).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.path), indent=2, allow_nan=False))
