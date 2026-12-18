"""Stress-test the registered repeat-STM harmonic on the held-out Oh B map."""
import argparse
import csv
from hashlib import md5
import os
from pathlib import Path
import resource

import numpy as np
from scipy.ndimage import gaussian_filter1d

from science_ipt_qmc_data import checked, cross, finish, read_stm, record
from science_ipt_runs import digest, json_dump
from science_ipt_stm_original import compare, device_b, oh_grid, verify
from science_ipt_stm_repeat import AXES, INSTRUMENT


STEP_GATE = -29.7
DEVICE = {'w': (6., 1.), 'a': (.25, .5), 'b': (.2, .2)}
BANDS = ((4., 22.), (4., 10.), (10.5, 16.), (16.5, 22.))


def samples(x, y, grid):
    if grid.min() < x.min()-1.e-10 or grid.max() > x.max()+1.e-10:
        raise ValueError('Sample outside native range')
    return np.column_stack([np.interp(grid, x, col) for col in y.T])


def projected(raw, key, e, step, offset=0.):
    # Independent quadrature: interpolate each trace and then integrate it over the kernel.
    z, k = cross(step, [v for label, v in DEVICE.items() if label != INSTRUMENT[key]])
    centers = -e+offset
    bound = min(centers.min()-raw['bias'][0], raw['bias'][-1]-centers.max())
    use = abs(z) <= min(11.25, bound+1.e-11)
    if not use.any() or k[~use].sum() > 1.e-7:
        raise ValueError('Bias offset would require extrapolation')
    query = centers[:, None]+z[use]
    return np.array([np.interp(query, raw['bias'], row)@(k[use]/k[use].sum())
                     for row in raw['didv'].T])


def scaled(y, e, mode, band):
    mask = (e >= band[0]) & (e <= band[1])
    if mode == 'logwing':
        ref = abs(e) >= 4.
    elif mode == 'loghole':
        ref = mask
    else:
        ref = np.ones_like(e, bool)
    # Trapezoid at the ends of each connected normalization interval.
    pairs = ref[:-1] & ref[1:]
    weights = np.r_[0., pairs.astype(float)]+np.r_[pairs.astype(float), 0.]
    weights /= weights.sum()
    if mode == 'normalized':
        return y[:, mask]/(y@weights)[:, None]
    if np.any(y <= 0.):
        raise ValueError('Logarithmic contrast requires positive conductance')
    ly = np.log(y)
    return ly[:, mask]-(ly@weights)[:, None]


def design(x, order, jump):
    smooth = np.polynomial.legendre.legvander((x-2.35)/1.15, order)
    if jump is not None:
        smooth = np.column_stack((smooth, x > jump))
    return smooth, np.column_stack((np.cos(2*np.pi*x), np.sin(2*np.pi*x)))


def harmonics(x, y, *, order=2, jump=None):
    smooth, pure = design(x, order, jump)
    q = np.linalg.qr(smooth, mode='reduced')[0]
    orthogonal = pure-q@(q.T@pure)
    coeff, _, rank, _ = np.linalg.lstsq(orthogonal, y-q@(q.T@y), rcond=None)
    if rank != 2:
        raise ValueError('Sine and cosine are not identifiable')
    return coeff, orthogonal


def stats(y, z):
    yy, zz, yz = np.sum(y*y), np.sum(z*z), np.sum(y*z)
    c = np.vdot(z[0]+1j*z[1], y[0]+1j*y[1])
    return dict(cosine=yz/np.sqrt(yy*zz), explained=(2*yz-zz)/yy,
                amplitude_ratio=np.sqrt(zz/yy), slope=yz/zz, phase=np.angle(c)/(2*np.pi))


def report(rows, name, key, x, obs, theory, e, *, modes=('normalized', 'log'),
           band=BANDS[0], order=2, jump=None):
    for mode in modes:
        y, h = harmonics(x, scaled(obs, e, mode, band), order=order, jump=jump)
        m, _ = harmonics(x, scaled(theory, e, mode, band), order=order, jump=jump)
        assert np.linalg.matrix_rank(h) == 2
        actual, forecast = h@y, h@m
        u, v = np.sum(actual**2), np.sum(forecast**2)
        rows.append(dict(case=name, target=key, n=len(x), metric=mode, **stats(y, m),
                         gram_condition=np.linalg.cond(h.T@h),
                         sample_cosine=np.sum(actual*forecast)/np.sqrt(u*v),
                         sample_explained=1.-np.sum((actual-forecast)**2)/u))


def distortions(x):
    yield 'ticks', .85-9.93*x
    yield 'wong_axis', .7-9.48*x
    for zero in (-.5, 0., .5):
        for stretch in (.97, 1., 1.03):
            yield f'gate_{zero:+.1f}_{stretch:.2f}', 1.+zero-10.*stretch*x
    # Orthogonal quadratic bow in filling with zeros at published integer labels.
    ripple = (x-2.)*(x-3.)
    for magnitude in (-.05, .05):
        yield f'bow_{magnitude:+.2f}', 1.-10.*(x+magnitude*ripple/max(abs(ripple)))


def stress(rows, maps, raw, x, e, step):
    qmc = maps['qmc2']
    jump = (1.-STEP_GATE)/10.
    for key in ('low', 'high', 'b'):
        y = maps[key]
        report(rows, 'nominal', key, x, y, qmc, e)
        report(rows, 'step_forecast', key, x, y, qmc, e, jump=jump)
        for order in (1, 3):
            report(rows, f'order_{order}', key, x, y, qmc, e, order=order)
        for i in range(4):
            a = np.arange(len(x))
            keep = (a < 6*i) | (a >= 6*(i+1))
            report(rows, f'drop_fold_{i}', key, x[keep], y[keep], qmc[keep], e)
            use = slice(i, i+21)
            report(rows, f'two_periods_{i}', key, x[use], y[use], qmc[use], e)
        keep = np.abs(x-jump) > .12
        report(rows, 'omit_step_neighbors', key, x[keep], y[keep], qmc[keep], e)
        for band in BANDS[1:]:
            report(rows, f'energy_{band[0]}_{band[1]}', key, x, y, qmc, e, band=band)
        for norm in ('logwing', 'loghole'):
            report(rows, 'other_norm', key, x, y, qmc, e, modes=(norm,))
        for sigma in (.5, 1.):
            measured, model = gaussian_filter1d(
                np.stack((y, qmc)), sigma/(e[1]-e[0]), axis=-1, mode='nearest')
            report(rows, f'blur_{sigma}', key, x, measured, model, e)
        g0, slope = AXES[key]
        for offset in (-1., -.5, .5, 1.):
            v = projected(raw[key], key, e, step, offset)
            obs = samples(raw[key]['gate'], v, g0-slope*x)
            report(rows, f'bias_{offset:+.1f}', key, x, obs, qmc, e)
    b = raw['b']
    native = projected(b, 'b', e, step)
    for name, gate in distortions(x):
        report(rows, name, 'b', x, samples(b['gate'], native, gate), qmc, e)
    for model in ('qmc1', 'qmc3', 'low', 'high', 'a', 'cpu_fc'):
        report(rows, f'control_{model}', 'b', x, maps['b'], maps[model], e)


def step_details(raw, e, step):
    native = projected(raw, 'b', e, step)
    w = raw['gate']
    i = np.searchsorted(w, STEP_GATE)
    mask = (e >= 4.) & (e <= 22.)
    ratio = np.log(native[i]/native[i-1])
    valid = (native > 0.).all(axis=1)
    inside = (w[1:] <= -11.) & (w[:-1] >= -34.) & valid[1:] & valid[:-1]
    k = np.flatnonzero(inside)
    contrasts = [scaled(native[j], e, 'log', BANDS[0]) for j in (k, k+1)]
    wing_steps = np.linalg.norm(contrasts[1]-contrasts[0], axis=1)/np.sqrt(mask.sum())
    target = wing_steps[np.flatnonzero(k == i-1)[0]]
    return dict(gates=w[i-1:i+1].tolist(), typical_log_ratio=np.median(ratio),
                log_ratio_p05_p95=np.quantile(ratio, [.05, .95]).tolist(),
                positive_bias_log_ratio=np.median(ratio[(e <= -4.) & (e >= -22.)]),
                hole_bias_log_ratio=np.median(ratio[mask]),
                relative_change_4_22=target, median_change=np.median(wing_steps),
                rank=int(np.sum(wing_steps > target)+1), count=len(k),
                nonpositive_gates=w[~valid].tolist(),
                nonpositive_bias=[(-e[native[j] <= 0.]).tolist() for j in np.flatnonzero(~valid)],
                gate_mean_included=[np.mean(native[j]) for j in (i-1, i)])


def compare_field_zero(file, reference, e, step):
    """Check whether Oh Fig. 4b at zero field repeats the Fig. 1f conductance."""
    expected = 'b0c7f5af7c5f6493ac49912365315c8e'
    if md5(file.read_bytes(), usedforsecurity=False).hexdigest() != expected:
        raise ValueError('Unexpected Oh Fig. 4b_1 file')
    w, g, a = oh_grid(file)
    w, g = w.round(4), g.round(4)
    _, i, j = np.intersect1d(w, reference['bias'].round(4), return_indices=True)
    _, k, l = np.intersect1d(g, reference['gate'].round(4), return_indices=True)
    first, second = a[np.ix_(i, k)], reference['didv'][np.ix_(j, l)]
    use = np.isfinite(first) & np.isfinite(second)
    first, second = first[use], second[use]
    offset, gain = np.linalg.lstsq(np.column_stack((np.ones(len(first)), first)), second, rcond=None)[0]
    result = dict(shape=list(a.shape), common_pixels=len(first), relative_identical_error=
                  np.max(abs(first-second))/np.ptp(second),
                  relative_affine_error=np.max(abs(offset+gain*first-second))/np.ptp(second),
                  offset=offset, gain=gain, exact_pixels=int(np.sum(first == second)))
    valid = np.isfinite(a).all(axis=0)
    if min(g[valid]) <= STEP_GATE <= max(g[valid]) and max(w) >= 39.25 and min(w) <= -39.25:
        r = dict(bias=w, gate=g[valid], didv=a[:, valid])
        result['step'] = step_details(r, e, step)
    return result


def predict(rows, key, x, maps, e, *, buffer=2, band=BANDS[0]):
    for mode in ('normalized', 'log'):
        y = scaled(maps[key], e, mode, band)
        smooth, sine = design(x, 2, None)
        grid = np.arange(len(x))
        for fold, te in enumerate(np.split(grid, 4)):
            tr = grid[(grid < te[0]-buffer) | (grid > te[-1]+buffer)]
            fit = smooth@np.linalg.pinv(smooth[tr])
            trend = fit@y[tr]
            periodic = np.c_[smooth, sine]
            candidates = {'mean': np.broadcast_to(y[tr].mean(axis=0), y.shape),
                          'linear': smooth[:, :2]@np.linalg.lstsq(smooth[tr, :2], y[tr], rcond=None)[0],
                          'quadratic': trend,
                          'periodic': periodic@np.linalg.lstsq(periodic[tr], y[tr], rcond=None)[0],
                          'interpolation': np.column_stack(
                              [np.interp(x, x[tr], col) for col in y[tr].T])}
            gains = {}
            for source in ('qmc2', 'qmc3', 'cpu_fc', 'a', 'low', 'high', 'b'):
                if source == key:
                    continue
                h, _ = harmonics(x, scaled(maps[source], e, mode, band))
                signal = sine@h
                signal -= fit@signal[tr]
                a = max(0., np.sum(signal[tr]*(y[tr]-trend[tr]))/np.sum(signal[tr]**2))
                for name, gain in ((source+'_unit', 1.), (source+'_fitted', a)):
                    candidates[name] = trend+gain*signal
                    gains[name] = gain
            for name, pred in candidates.items():
                error = y[te]-pred[te]
                rows.append(dict(target=key, metric=mode, e_min=band[0], e_max=band[1],
                                 buffer=buffer, fold=fold,
                                 first=x[te[0]], last=x[te[-1]], n_train=len(tr), method=name,
                                 gain=gains.get(name), shape=np.sum(error**2),
                                 delta=np.sum(np.diff(error, axis=0)**2)))


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--primary', type=Path, default=Path('outputs/primary/stm'))
    parser.add_argument('--bank', type=Path, default=Path('outputs/oh_transfer_fine'))
    parser.add_argument('--oh-field-zero', type=Path)
    args = parser.parse_args()
    sources = verify(args.primary)
    for name in ('oh.pdf', 'wong.pdf'):
        sources[str(args.primary/name)] = digest(args.primary/name)
    diffs = compare(args.primary, sources)
    meta = checked(args.bank, sources)
    step = meta['step']
    raw = read_stm(sources)
    raw['a'], raw['b'] = raw.pop('oh'), device_b(args.primary)
    with np.load(args.bank/'profiles.npz', allow_pickle=False) as f:
        x, e = f['x'], f['e']
        maps = {k: f[k] for k in ('qmc1', 'qmc2', 'qmc3', 'cpu_fc')}
        diffs = dict(diffs)
        for key, r in raw.items():
            v = projected(r, key, e, step)
            g0, slope = AXES[key]
            maps[key] = samples(r['gate'], v, g0-slope*x)
            rel = np.max(abs(maps[key]-f[key]))/np.max(f[key])
            if rel > 2.e-12:
                raise ArithmeticError(f'Independent instrument operator disagrees for {key}: {rel}')
            diffs[key+'_operator'] = rel
    harm, cv = [], []
    stress(harm, maps, raw, x, e, step)
    for key in ('low', 'high', 'b'):
        predict(cv, key, x, maps, e)
    predict(cv, 'b', x, maps, e, buffer=3)
    predict(cv, 'b', x, maps, e, band=BANDS[-1])
    step_check = step_details(raw['b'], e, step)
    if args.oh_field_zero is not None:
        sources[str(args.oh_field_zero)] = digest(args.oh_field_zero)
        step_check['fig4b_zero'] = compare_field_zero(args.oh_field_zero, raw['b'], e, step)
    record(args.out, sources, step=step, fwhm=meta['fwhm'], axes=meta['axes']['main'],
           compare=diffs, source_script={Path(__file__).name: digest(Path(__file__))},
           rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
           cpus=len(os.sched_getaffinity(0)))
    write_csv(args.out/'harmonics.csv', harm)
    write_csv(args.out/'blocks.csv', cv)
    json_dump(args.out/'step.json', step_check)
    finish(args.out)


if __name__ == '__main__':
    main()
