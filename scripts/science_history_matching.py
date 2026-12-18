"""Run the fixed Wong low history matching experiment on a local snapshot."""

import argparse
import csv
from dataclasses import asdict
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import shlex
import sys
import time

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter

from cascade_science.fit import wong_on_grid
from cascade_science.forward import BOUNDS, Nuisance, hypotheses, load_theory, render
from cascade_science.history_matching import (BIAS, COARSE, DELTAS, FINE, NOISE, NU,
                                              merge, minimax, moments, regions, search)


def write_rows(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def controls(theory, seed, cal, test):
    """Independent continuous instrument draws. Reuse latent draws across noise levels."""
    masks = regions()
    rows = []
    maps = np.empty(((3 * cal + 4 * test) * len(theory.points), len(NU), len(BIAS)))
    for split, repeats in [('cal', cal), ('test', test)]:
        for rep in range(repeats):
            for i, point in enumerate(theory.points):
                key = [seed, int(split == 'test'), rep, i]
                rng = np.random.default_rng(key)
                h = Nuisance(*rng.uniform(*np.asarray(BOUNDS).T))
                x = render(theory, NU, BIAS, h, model=i)[0].astype(float)
                clean = 10 + 5 * (x - x.mean()) / x.std()
                smooth = gaussian_filter(rng.normal(size=x.shape), (1.2, 1.6))
                noise = rng.normal(size=x.shape) + smooth / smooth.std()
                noise -= noise.mean()
                noise /= noise.std()
                levels = [(s, 0.) for s in NOISE]
                if split == 'test':
                    levels.append((0.5, 2.5))
                    drift = gaussian_filter(rng.normal(size=x.shape), (6., 8.))
                    drift -= drift.mean()
                    drift /= max(np.sqrt(np.mean(drift[mask]**2)) for mask in masks)
                for sigma, delta in levels:
                    maps[len(rows)] = clean + sigma * noise
                    if delta:
                        maps[len(rows)] += delta * drift
                    rows.append(dict(split=split, repeat=rep, truth=i, name=point.name,
                                     noise=sigma, drift=delta, **asdict(h)))
    return maps, rows


def run(args, root, out):
    start = time.perf_counter()
    theory = load_theory(root)
    panel = root / 'experiment/wong2020/fig1c_low_res.npz'
    with np.load(panel, allow_pickle=False) as source:
        y = wong_on_grid(source, NU, BIAS)['didv']
    if not np.isfinite(y).all():
        raise ValueError('Non-finite pixels in Wong low')
    design = hypotheses(args.power, args.seed)
    masks = regions()
    weights = [int(r.sum()) for r in masks]
    here = Path(__file__).resolve().parents[1]
    sources = [here / 'src/cascade_science' / name for name in
               ('forward.py', 'fit.py', 'history_matching.py')] + [Path(__file__).resolve()]
    metadata = dict(
        command=shlex.join([sys.executable, *sys.argv]), base='fe5ffdc0686ade31cb8f425cb33fd77f183d450a',
        forward_blob='9ba5b8dddb99574471e7897e5a5fe01982a695d9',
        snapshot='ef23a5e19f3c90fa8114f0d4e3abea8d5b35e693',
        inputs={str(p.relative_to(root)): digest(p) for p in (*theory.files, panel)},
        code={str(p.relative_to(here)): digest(p) for p in sources},
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        platform=platform.platform(), cpu=platform.processor(), threads={
            k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
        seed=args.seed, synthetic_seed=args.seed + 1, power=args.power,
        settings=len(design), cal=args.cal, test=args.test, noise=NOISE, deltas=DELTAS,
        bounds=BOUNDS, regions=dict(zip(FINE, weights)), iterations=dict(real=36, synthetic=21),
        block_settings=12, block_targets=128, observed_mean=float(y.mean()), observed_sd=float(y.std()))
    if Path('/proc/cpuinfo').exists():
        metadata['cpu'] = next(line.split(':')[1].strip() for line in
                               Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in line)
    write_rows(out / 'instruments.csv', [dict(index=i, **asdict(h)) for i, h in enumerate(design)])
    write_rows(out / 'library.csv', [dict(index=i, **asdict(p)) for i, p in enumerate(theory.points)])
    pseudo, rows = controls(theory, args.seed + 1, args.cal, args.test)
    write_rows(out / 'trials.csv', rows)
    pseudo -= pseudo.mean((1, 2), keepdims=True)
    n = len(theory.points)
    scores = np.full((2, n, len(rows)), np.inf)
    recorded = {k: [] for k in ['fine', 'coarse', 'gain', 'offset', 'local', 'omit']}
    count = [0, 0]
    for first in range(0, len(design), 12):
        block = design[first:first + 12]
        x = np.empty((n * len(block), *y.shape))
        for k, h in enumerate(block):
            x[k*n:(k+1)*n] = render(theory, NU, BIAS, h)
        center = x.mean((1, 2), keepdims=True)
        scale = x.std((1, 2), keepdims=True)
        x -= center
        x /= scale
        real = moments(x, (y - y.mean())[None], masks)
        for name, m in [('fine', real), ('coarse', merge(real, weights))]:
            paired = m.select(np.arange(len(x)), np.zeros(len(x), int))
            errors, gain, offset = minimax(paired, 36)
            recorded[name].append(np.sqrt(errors.T))
            if name == 'fine':
                gain /= scale.ravel()
                recorded['gain'].append(gain)
                recorded['offset'].append(offset + y.mean() - gain * center.ravel())
                local = paired.vy - np.maximum(paired.cov, 0)**2 / paired.vx
                recorded['local'].append(np.sqrt(np.maximum(local.T, 0)))
                omit = []
                for r in range(len(FINE)):
                    sub = type(paired)(*(v[np.arange(len(FINE)) != r] for v in
                                        (paired.mx, paired.my, paired.vx, paired.vy, paired.cov)))
                    omit.append(np.sqrt(minimax(sub, 36)[0].max(0)))
                recorded['omit'].append(np.stack(omit, axis=1))
        for j in range(0, len(rows), 128):
            sl = slice(j, j + 128)
            m = moments(x, pseudo[sl], masks)
            count[0] += search(m, n, scores[0, :, sl], 21)
            count[1] += search(merge(m, weights), n, scores[1, :, sl], 21)
        print(f'{first + len(block)}/{len(design)}  {time.perf_counter()-start:.1f}s  {count}', flush=True)
        if first < len(design)//2 <= first + len(block):
            np.save(out / 'partial.npy', scores)
            metadata['partial_settings'] = first + len(block)
    if not np.isfinite(scores).all():
        raise ArithmeticError('Nonfinite search scores')
    np.save(out / 'scores.npy', scores)
    np.savez_compressed(out / 'observed.npz', **{
        key: np.concatenate(values).reshape(len(design), n, -1) for key, values in recorded.items()})
    metadata.update(seconds=time.perf_counter()-start, solved=count,
                    full_pairs=len(design)*n*len(rows))
    with (out / 'run.json').open('x') as f:
        json.dump(metadata, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--power', type=int, default=9, choices=range(2, 11))
    parser.add_argument('--cal', type=int, default=4)
    parser.add_argument('--test', type=int, default=6)
    parser.add_argument('--seed', type=int, default=20261215)
    args = parser.parse_args()
    data = Path(os.environ.get('CASCADE_HUNTERS_DATA', ''))
    if not data.is_absolute() or not data.is_dir() or args.output.resolve().is_relative_to(data.resolve()):
        parser.error('Use an absolute local CASCADE_HUNTERS_DATA and a separate output directory')
    if min(args.cal, args.test) < 1 or args.seed < 0:
        parser.error('Expected positive repeat counts and a nonnegative seed')
    args.output.mkdir(parents=True, exist_ok=False)
    run(args, data, args.output)
