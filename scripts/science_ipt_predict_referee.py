"""Audit the blocked Wong forecast and the fixed-period spectral projection."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from science_ipt_observable_bank import ENERGY, NU
from science_ipt_runs import CONTROL, data_path, digest
from science_ipt_stm import kernel
from science_ipt_stm_predict import SETTINGS, SOURCES, sampling


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def normal(values, energy):
    weights = np.r_[.5, np.ones(len(energy) - 2), .5]
    weights /= weights.sum()
    return values / (values @ weights)[..., None] * np.sqrt(weights)


def load(nu, level, setting):
    opt = SETTINGS[setting]
    observed = {}
    for name, side in [('low', 1), ('low', -1), ('high', -1), ('oh', 1), ('oh', -1)]:
        with np.load(data_path() / 'experiment' / SOURCES[name], allow_pickle=False) as f:
            x, bias, values = f['gate'], f['bias'], f['didv']
        center, scale = (3.7, 12.12) if name == 'oh' else (.7, 9.48)
        gate = center + side * scale * nu
        rows = np.array([np.interp(gate, x, row) for row in values]).T
        if side < 0:
            bias, rows = -bias[::-1], rows[:, ::-1]
        response, _ = sampling(bias, opt, oh=name == 'oh')
        observed[name, side] = normal(rows @ response.T, opt.energy)
    folder = Path('outputs/instruments')
    names = [r['name'] for r in records(folder / 'models.csv')]
    response, _ = sampling(ENERGY, opt, oh=False)
    take = np.searchsorted(NU, nu)
    np.testing.assert_array_equal(NU[take], nu)
    spectral = []
    for name in names:
        with np.load(folder / level / (name + '.npz'), allow_pickle=False) as f:
            assert np.all(f['present'][take])
            spectral.append(f['p6'][take, 0] @ response.T)
    return observed, names, normal(np.array(spectral), opt.energy)


def forecast(nu, y, bank, names, csv_file, level, setting):
    rows = records(csv_file)
    totals = np.zeros((3, 2))
    for fold in range(6):
        test = np.flatnonzero((nu >= (2 + 6 * fold) / 10) & (nu <= (7 + 6 * fold) / 10))
        train = np.flatnonzero((nu < 6 * fold / 10) | (nu > (9 + 6 * fold) / 10))
        pairs = np.isclose(np.diff(nu[test]), .1)
        take = np.argmin(np.sum((bank[:, train] - y[train]) ** 2, axis=(1, 2)))
        line = np.column_stack([np.ones(len(nu)), nu])
        linear = line @ np.linalg.lstsq(line[train], y[train], rcond=None)[0]
        interp = np.array([np.interp(nu, nu[train], channel) for channel in y[train].T]).T
        for i, (pred, source, method) in enumerate([(linear, 'data', 'linear'),
                                                    (interp, 'data', 'interpolate'),
                                                    (bank[take], level, 'direct')]):
            row, = [r for r in rows if r['setting'] == setting and r['fold'] == str(fold)
                    and r['level'] == source and r['method'] == method
                    and r['pool'] == ('base' if i < 2 else 'free')]
            e = (pred-y)[test]
            pair = np.array([np.sum(e**2), np.sum(np.diff(e, axis=0)[pairs]**2)])
            np.testing.assert_allclose(pair, [float(row[k]) for k in ['shape', 'delta']], atol=1e-11)
            if i == 2:
                assert row['winner'] == names[take]
            totals[i] += pair
        print('fold', level, setting, fold, len(train), len(test), pairs.sum(), names[take])
    print('total', level, setting, totals.tolist())


def audit_tables(folder):
    groups = defaultdict(list)
    for row in records(folder / 'forecast.csv'):
        if row['fold'] != 'transfer':
            key = tuple(row[k] for k in ('setting', 'level', 'method', 'pool'))
            groups[key].append((float(row['shape']), float(row['delta'])))
    for setting in sorted({k[0] for k in groups}):
        keys = [k for k in groups if k[0] == setting]
        simple = np.min([np.sum(groups[k], axis=0) for k in keys if k[1] == 'data'], axis=0)
        ipt = np.min([np.sum(groups[k], axis=0) for k in keys if k[1] != 'data'], axis=0)
        print('table minima', folder.name, setting, simple.tolist(), ipt.tolist())
    rows = records(folder / 'harmonic.csv')
    for level in sorted({r['level'] for r in rows if r['level'] != 'data'}):
        best = max((r for r in rows if r['level'] == level and r['setting'] == 'main'),
                   key=lambda r: float(r['explained']))
        print('best raw harmonic', folder.name, level, best['name'], best['explained'])


def harmonic(nu, signal, period=1.):
    # Residualize both harmonics against the trend by QR, then solve a 2-column fit.
    x = nu - nu.mean()
    q, _ = np.linalg.qr(np.column_stack([np.ones(len(x)), x, x**2]))
    waves = np.column_stack([np.cos(2*np.pi*nu/period), np.sin(2*np.pi*nu/period)])
    return np.linalg.lstsq(waves-q@(q.T@waves), signal-q@(q.T@signal), rcond=None)[0]


def compare(target, pred):
    prod = np.vdot(pred[0] + 1j*pred[1], target[0] + 1j*target[1])
    return np.angle(prod)/(2*np.pi), 1 - np.sum((target-pred)**2)/np.sum(target**2)


def raw_gate_support(nu):
    with np.load(data_path() / 'experiment' / SOURCES['low'], allow_pickle=False) as f:
        gates = f['gate']
    high = np.searchsorted(gates, .7 + 9.48 * nu)
    low = high - 1
    minimum = []
    for i, test in enumerate(np.split(np.arange(len(nu)), 6)):
        train = np.flatnonzero((np.arange(len(nu)) < test[0]-2) | (np.arange(len(nu)) > test[-1]+2))
        test_gates = gates[np.r_[low[test], high[test]]]
        train_gates = gates[np.r_[low[train], high[train]]]
        separation = float(np.min(abs(test_gates[:, None] - train_gates)))
        assert separation > 0, i
        minimum.append(separation)
    print('minimum raw train/test gate separations V', minimum)


def main():
    full = Path('outputs/predict11')
    archive = Path('outputs/predict_archive')
    for folder in [full, archive]:
        manifest = json.loads((folder / 'digest.json').read_text())
        assert all(digest(folder / f) == value for f, value in manifest.items())
        audit_tables(folder)
    nu = np.array(json.loads((full / 'run.json').read_text())['settings']['nu'])
    raw_gate_support(nu)
    response = np.convolve(kernel(.025, 6., 1., 192), kernel(.025, .25, .5, 192))
    positive = response[len(response)//2:]
    half = np.flatnonzero(positive <= positive[0]/2)[0]
    energy = np.array([half, half - 1]) * .025
    width = 2 * np.interp(positive[0]/2, positive[half-1:half+1][::-1], energy)
    print('cross-convolution FWHM meV', width)
    for level, setting in [('cpu', 'main'), ('sixteenth', 'main'), ('cpu', 'inner')]:
        obs, names, bank = load(nu, level, setting)
        y = obs['low', 1]
        forecast(nu, y, bank, names, full / 'forecast.csv', level, setting)
        if level != 'cpu':
            continue
        for lo, hi in [(.2, 3.7), (.5, 3.4), (.8, 3.1)]:
            sel = (nu >= lo) & (nu <= hi)
            base = harmonic(nu[sel], y[sel])
            print('harmonic', setting, lo, hi, np.linalg.norm(base))
            for name, v in list(obs.items())[1:] + [(CONTROL, bank[names.index(CONTROL)])]:
                h = harmonic(nu[sel], v[sel])
                print(name, np.linalg.norm(h), *compare(h, base), *compare(base, h))
    short = np.array(json.loads((archive / 'run.json').read_text())['settings']['nu'])
    obs, names, bank = load(short, 'archive', 'main')
    forecast(short, obs['low', 1], bank, names, archive / 'forecast.csv', 'archive', 'main')
    for x in [nu, np.arange(200)/10]:
        second = np.sin(4*np.pi*x)
        third = np.sin(6*np.pi*x)
        for name, signal in [('step', x >= 2.), ('second', second), ('second+third', second+third)]:
            print('control', len(x), name, np.linalg.norm(harmonic(x, signal[:, None])))


if __name__ == '__main__':
    main()
