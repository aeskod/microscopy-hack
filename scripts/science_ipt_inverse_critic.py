"""Audit parameter selection, matched support and transfer of registered STM spectra."""
import argparse
import json
from pathlib import Path

import numpy as np

from cascade_science.periodic_spectra import baselines, basis, losses, normalized, predictor
from cascade_science.sample_inverse import estimate
from cascade_science.tunnel_transfer import Band
from science_ipt_impact import fetch
from science_ipt_observable_bank import NU
from science_ipt_qmc_data import checked, finish, read_stm, record
from science_ipt_runs import digest
from science_ipt_sample_inverse import LEVELS, scenes
from science_ipt_stm_original import verify
from science_ipt_stm_predict import SETTINGS, state_bank


CORE = ('cpu', 'fp64', 'quarter', 'eighth')
METHODS = ('shape', 'difference', 'static', 'trend', 'gain2')
SCANS = ('low', 'high', 'b', 'a')


def edges(x, use):
    return use[:-1] & use[1:] & np.isclose(np.diff(x), .1, rtol=0., atol=1.e-10)


def support(x, use):
    edge = edges(x, use)
    n, steps = int(use.sum()), int(edge.sum())
    near = [bool(np.any(edge & (abs(x[:-1]+.05-center) <= .101))) for center in (2, 3)]
    return dict(n=n, steps=steps, near=near, adequate=n >= 12 and steps >= 8 and all(near),
                rows=x[use].tolist())


def partitions(x, use):
    nu = np.rint(10*x).astype(int)
    for center in (2, 3):
        delta = abs(nu-10*center)
        train, test = use & (delta > 3), use & (delta <= 2)
        if train.sum() >= 6 and edges(x, train).any() and edges(x, test).any():
            yield str(center), np.flatnonzero(train), np.flatnonzero(test)


def measure(x, truth, value, test):
    l = losses(truth, value, test, x)
    return dict(shape=l['shape']/l['n'], difference=l['delta']/l['pairs'] if l['pairs'] else None)


def repeat_distance(x, y, use, method):
    tr = np.flatnonzero(use)
    pairs = [(k, 'low') for k in ('high', 'b') if k in y]
    return {k: np.sqrt(estimate(x, y[k], y[s][None], tr, method).error[0]) for k, s in pairs}


def rank(x, z, y, use, names, params, method):
    tr = np.flatnonzero(use)
    if len(tr) < 6 or (method == 'difference' and not edges(x, use).any()):
        return {}
    repeat_method = 'trend' if method == 'gain2' else method
    repeat = repeat_distance(x, y, use, repeat_method)
    scale = min(repeat.values())
    fits, table = {}, {}
    for k, obs in y.items():
        fits[k] = estimate(x, obs, z, tr, method)
    errors = {k: fit.error for k, fit in fits.items()}
    if 'b' in y:
        errors['joint'] = (errors['low']+errors['b'])/2.
    for k, loss in errors.items():
        order = np.argsort(loss, kind='stable')
        distance = np.sqrt(loss)
        best = order[0]
        keep = order[distance[order] <= distance[best]+scale]
        alternatives = {name: {str(value): float(distance[params[:, j] == value].min()
                                                   - distance[best])
                               for value in np.unique(params[:, j])}
                        for j, name in enumerate(('theta', 'eps', 'w'))}
        table[k] = dict(best=names[best], second=names[order[1]], params=params[best].tolist(),
                        error=loss[best], gap=distance[order[1]]-distance[best],
                        gains=fits[k].gain[best] if k in fits else None, near=len(keep),
                        near_params={name: np.unique(params[keep, j]).tolist()
                                     for j, name in enumerate(('theta', 'eps', 'w'))},
                        marginal_gap=alternatives,
                        top5=names[order[:5]].tolist(), scores=dict(zip(names, loss.tolist())))
    return dict(support=support(x, use), repeat=repeat, scans=table)


def predictive(x, z, y, use, names, method):
    """Select on low only. Compare source-only transfer and guarded in-scan forecasts."""
    low = y['low']
    tr = np.flatnonzero(use)
    t = estimate(x, low, z, tr, method)
    i = np.argmin(t.error)
    transfer = {}
    trend = predictor(basis(x, 2), tr)@low[tr]
    for k in ('high', 'b', 'a'):
        if k not in y:
            continue
        source = dict(ipt=t.predicted[i], copy_low=low, mean_atlas=z.mean(axis=0), quadratic=trend,
                      mean_low=np.broadcast_to(low[tr].mean(axis=0), low.shape))
        transfer[k] = {key: measure(x, y[k], value, tr) for key, value in source.items()}
    held = {}
    for center, train, test in partitions(x, use):
        fold = estimate(x, low, z, train, method)
        j = np.argmin(fold.error)
        horizon = dict(ipt=fold.predicted[j], **baselines(x, low, train))
        held[center] = dict(chosen=names[j], train=x[train].tolist(), test=x[test].tolist(),
                            losses={k: measure(x, low, v, test) for k, v in horizon.items()})
    return dict(chosen=names[i], gain=t.gain[i], transfer=transfer, blocks=held)


def paired(x, z, y, names, params, mask, nominal, method):
    """Pairwise diagnostics at one mask per pair, never a rank over differing masks."""
    result = {}
    for k, obs in y.items():
        row = nominal['scans'][k]
        i = np.flatnonzero(names == row['best'])[0]
        candidates = []
        for j in range(len(z)):
            if i == j:
                continue
            use = mask[[i, j]].all(axis=0)
            info = support(x, use)
            if not info['adequate']:
                continue
            tr = np.flatnonzero(use)
            a, b = np.sqrt(estimate(x, obs, z[[i, j]], tr, method).error)
            repeat = min(repeat_distance(x, y, use, 'trend' if method == 'gain2' else method).values())
            separation = np.sqrt(estimate(x, z[i], z[j:j+1], tr, method).error[0])
            candidates.append(dict(name=names[j], params=params[j].tolist(), n=info['n'],
                                   steps=info['steps'], gap=b-a, repeat=repeat, separation=separation))
        result[k] = dict(best=names[i], candidates=candidates)
    return result


def screening(x, z, y, names, params, mask, method):
    """Matched epsilon comparisons at the independently measured angle and fixed w."""
    result = {}
    angle = params[:, 0] == 1.06
    for w in np.unique(params[angle, 2]):
        keep = angle & (params[:, 2] == w)
        if keep.sum() < 2:
            continue
        use = mask[keep].all(axis=0)
        info = support(x, use)
        info['rank'] = rank(x, z[keep], y, use, names[keep], params[keep], method)
        tr = np.flatnonzero(use)
        if info['adequate']:
            ids = np.flatnonzero(keep)
            distances = [dict(first=names[i], second=names[j], distance=np.sqrt(
                estimate(x, z[i], z[j:j+1], tr, 'trend' if method == 'gain2' else method).error[0]))
                         for i in ids for j in ids if i < j]
            info['separation'] = distances
        result[str(w)] = info
    return result


def synthetic(x, cpu, other, use):
    tr = np.flatnonzero(use)
    found = [np.argmin(estimate(x, y, other, tr, 'shape').error) for y in cpu]
    return dict(exact=int(np.sum(np.arange(len(cpu)) == found)), tried=len(cpu))


def write(path, value):
    with path.open('w') as output:
        json.dump(value, output, allow_nan=False)
        output.write('\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--levels', nargs='+', default=LEVELS, choices=LEVELS)
    args = p.parse_args()
    repeat, primary = Path('outputs/oh_transfer'), Path('outputs/primary/stm')
    banks = [Path('outputs')/key for key in ('instruments', 'instruments6_quarter', 'instruments6_hybrid')]
    names, params, files, sources = fetch(banks)
    names = np.array(names)
    sources.update(verify(primary))
    sources[str(Path(__file__).resolve())] = digest(Path(__file__))
    for k in ('sample_inverse', 'sample_extra'):
        checked(Path('outputs')/k, sources)
    raw = read_stm(sources)
    e = SETTINGS['main'].energy
    at, op, registered = scenes(raw, primary, repeat, e, sources, True)
    wide_at, wide_op, wide = scenes(raw, primary, repeat, e, sources, False)
    record(args.out, sources, levels=args.levels, protocol='ipt_inverse_critic_ru.md')

    x = NU[at]
    wide_x = NU[wide_at]
    wide_common = np.isin(wide_at, at)
    all_x = np.ones(len(x), bool)
    angle = params[:, 0] == 1.06
    banks, wide_banks, verified, physical = {}, {}, {}, {}
    for key in args.levels:
        banks[key] = np.empty((len(names), len(x), 2, len(e)))
        wide_banks[key] = np.empty((len(names), len(wide_x), len(e)))
        verified[key] = np.empty((len(names), len(x)), bool)
        physical[key] = np.empty_like(verified[key])
        for i, path in enumerate(files[key]):
            v, ok, margin, present = state_bank([path], wide_at)
            if not present.all():
                raise ValueError(f'Missing nominal state in {path}')
            banks[key][i] = v[0, wide_common]@op.T
            wide_banks[key][i] = v[0, :, 0]@wide_op.T
            verified[key][i] = ok[0, wide_common]
            physical[key][i] = verified[key][i] & (margin[0, wide_common] >= -1.e-5)
    across = {label: np.logical_and.reduce([m[k] for k in CORE if k in m])
              for label, m in (('verified', verified), ('pair', physical))}
    write(args.out/'models.json', dict(names=names.tolist(), params=params.tolist(), levels=args.levels))
    obs = {k: normalized(v, e) for k, v in registered['main'].items()}
    crop = abs(e) <= 24.
    log = Band.interval(e, 0., e[-1]).transform

    for key in args.levels:
        current = {}
        print(key, flush=True)
        f, c = banks[key].transpose(2, 0, 1, 3)
        z = normalized(f, e)
        for method in METHODS:
            current[method] = nominal = rank(x, z, obs, all_x, names, params, method)
            nominal['prediction'] = predictive(x, z, obs, all_x, names, method)
            if method in ('shape', 'difference', 'trend', 'gain2'):
                nominal['paired'] = paired(x, z, obs, names, params, physical[key], nominal, method)
            nominal['masks'] = {}
            for scope, mask in (('level_verified', verified[key]), ('level_pair', physical[key]),
                                *across.items()):
                all_use, angle_use = mask.all(axis=0), mask[angle].all(axis=0)
                mask_ = dict(all=support(x, all_use), known=support(x, angle_use))
                if mask_['all']['adequate']:
                    mask_['all']['rank'] = rank(x, z, obs, all_use, names, params, method)
                if mask_['known']['adequate']:
                    mask_['known']['rank'] = rank(x, z[angle], obs, angle_use, names[angle],
                                                  params[angle], method)
                mask_['fixed_w'] = screening(x, z, obs, names, params, mask, method)
                nominal['masks'][scope] = mask_
        variations = current['variations'] = {}
        for setting, truth in registered.items():
            if setting == 'main':
                continue
            other = {k: normalized(v, e) for k, v in truth.items()}
            variations[setting] = {m: rank(x, z, other, all_x, names, params, m)
                                   for m in ('shape', 'difference', 'trend')}
        f_wide = wide_banks[key]
        wide_y = {short: normalized(wide['main'][full], e) for short, full in
                  zip(SCANS[:2], ('low_h', 'high_h'), strict=True)}
        contrasts = {
            'mix': (x, normalized(f+.1*c, e), obs, all_x),
            'fc': (x, normalized(f+c, e), obs, all_x),
            'crop': (x, normalized(f[..., crop], e[crop]),
                     {k: normalized(v[..., crop], e[crop]) for k, v in registered['main'].items()}, all_x),
            'wide_on_common': (wide_x, normalized(f_wide, e), wide_y, wide_common),
            'wide': (wide_x, normalized(f_wide, e), wide_y, np.ones(len(wide_x), bool)),
            'log': (x, log(f), {k: log(v) for k, v in registered['main'].items() if np.min(v) > 0}, all_x),
        }
        for label, (axis, other, truth, use) in contrasts.items():
            variations[label] = {m: rank(axis, other, truth, use, names, params, m)
                                 for m in ('shape', 'difference', 'static', 'trend', 'gain2')}
        if 'cpu' in banks:
            cpu = normalized(banks['cpu'][:, :, 0], e)
            single = verified[key] & verified['cpu']
            common = single.all(axis=0)
            current['synthetic'] = {'nominal': synthetic(x, cpu, z, all_x),
                                    'verified_support': support(x, common)}
            if support(x, common)['adequate']:
                current['synthetic']['verified'] = synthetic(x, cpu, z, common)
            complete = single.all(axis=1)
            if complete.sum() >= 5:
                current['synthetic']['complete'] = synthetic(x, cpu[complete], z[complete], all_x)
        write(args.out/(key+'.json'), current)
    finish(args.out)


if __name__ == '__main__':
    main()
