"""Same chip (Wong A / Oh B) transfer at a common instrument function. Holes, E=-eV."""
import argparse
from pathlib import Path

import numpy as np

from cascade_science.periodic_spectra import (baselines, basis, blocks, coefficients,
                                              harmonic_match, losses, normalized)
from cascade_science.qmc_spectra import contrast_stats, energy_matrix, linear_grid, read_local
from cascade_science.tunnel_transfer import Band, profile
from science_ipt_impact import fetch
from science_ipt_observable_bank import NU, ENERGY
from science_ipt_qmc_data import cross, record, read_stm, finish
from science_ipt_runs import data_path, digest, CONTROL
from science_ipt_stm_original import verify, compare, device_b
from science_ipt_stm_predict import SETTINGS, state_bank
from science_ipt_weights import write_csv

DEVICES = {"w": (6., 1.), "a": (.25, .5), "b": (.2, .2), "d": (.20, .15), "g": (.2, .06)}
AXES = {"low": (.7, 9.48), "high": (.7, 9.48), "a": (3.5, 12.12),
        "b": (1., 10.), "d": (3.5, 12.12)}
INSTRUMENT = {"low": "w", "high": "w", "a": "a", "b": "b", "d": "d"}


def operator(w, e, step, include, *, crop=11.25):
    z, k = cross(step, [DEVICES[i] for i in include])
    use = abs(z) <= crop
    if k[~use].sum() > 3.e-8:
        raise ValueError("Insufficient bandwidth")
    return energy_matrix(w, e, z[use], k[use]/k[use].sum())


def from_scan(raw, e, step, include):
    """Complete missing kernels before gate sampling. Reflect both measured axes."""
    op = operator(raw["bias"], -e, step, include)
    return (op@raw["didv"]).T


def signal(raw, projected, x, axis):
    zero, scale = axis
    if scale <= 0:
        raise ValueError("Use positive volts per filling")
    m, _ = linear_grid(raw["gate"], zero-scale*x)
    return m@projected


def settings():
    yield "main", AXES
    yield "same_figure", dict(AXES, b=AXES["high"])
    yield "ticks", dict(AXES, b=(.85, 9.93))
    yield "oh37", dict(AXES, a=(3.7, 12.12))
    for origin in ("b", "w"):
        for shift in (-.5, 0., .5):
            for stretch in (.97, 1., 1.03):
                if not shift and stretch == 1.:
                    continue
                keys = ("b",) if origin == "b" else ("low", "high")
                yield f"{origin}_{shift:+.1f}_{stretch:.2f}", {
                    k: (offset+shift, slope*stretch) if k in keys else (offset, slope)
                    for k, (offset, slope) in AXES.items()}


def theory(energy, step, x, sources, banks, levels):
    names, _, files, observed = fetch(banks)
    sources.update(observed)
    z, k = cross(step, [DEVICES[i] for i in "wab"])
    root = data_path()/"theory/qmc"
    maps = {}
    for g in (1, 2, 3):
        raw = read_local(root, g)
        for f in (root/f"cascade_plot_{g}").glob("*.dat"):
            sources[str(f)] = digest(f)
        maps[f"qmc{g}"], gaps = raw.sample(raw.measure(energy, z, k), x, side=-1)
        sources[f"qmc{g}_brackets"] = gaps.tolist()
    op = operator(ENERGY, energy, step, "ab")
    ids = np.flatnonzero(np.isin(NU, x))
    if not np.array_equal(NU[ids], x):
        raise ValueError("Non-nominal IPT grid")
    for level in levels:
        r = files[level][names.index(CONTROL)]
        y, verified, _, present = state_bank([r], ids)
        if not present.all():
            raise ValueError("Incomplete control")
        sources[level+"_verified"] = verified[0].tolist()
        maps[level+"_fc"] = y[0].sum(axis=1)@op.T
        maps[level+"_f"] = y[0, :, 0]@op.T
    return maps


def partial(x, y, z, tr, order):
    a, b, g, _, _ = profile(x, y, z[None], tr, order)
    return a, b[0], g[0]


def evaluate(cv, base, x, y, models, count, *, cyclic=False):
    """Train on target rows outside the guarded block. Other maps are independent inputs."""
    for i, (tr, te) in enumerate(blocks(len(x), count=count)):
        def add(key, kind, gain, pred, shift=0):
            cv.append(dict(**base, fold=i, name=key, model=kind, gain=gain, shift=shift,
                           **losses(y, pred, te, x)))
        for name, pred in baselines(x, y, tr).items():
            add("data", name, None, pred)
        for key, z in models.items():
            for degree in (0, 2):
                a, b, g = partial(x, y, z, tr, degree)
                add(key, f"unit{degree}", 1., a+b)
                add(key, f"fit{degree}", g, a+g*b)
            if cyclic and key in AXES:
                for shift in range(1, len(x)):
                    a, b, g = partial(x, y, np.roll(z, shift, axis=0), tr, 0)
                    add(key, "fit0", g, a+g*b, shift)


def inner_tests(bands, cv, forecasts, x, e, maps, target, step_name, *, short=False):
    """Harmonic estimated on theory or another device, never on held-out target data."""
    b = Band.interval(e, 0, e[-1])
    hz = basis(x, harmonic=True)[:, -2:]
    keep = (e >= 4) & (e <= 22)
    if not keep.any():
        raise ValueError("Missing preselected energy window")
    for metric in ("log", "normalized"):
        def transform(y):
            return (b.transform(y) if metric == "log" else normalized(y, e))[:, keep]

        y = transform(maps[target])
        actual = coefficients(y, x)
        models = {}
        base = dict(setting=step_name, scope="short" if short else "full",
                    target=target, metric=metric)
        for key, data in maps.items():
            if key == target:
                continue
            h = coefficients(transform(data), x)
            bands.append(dict(**base, name=key, **harmonic_match(actual, h)))
            models[key] = hz@h
        if not short:
            evaluate(forecasts, dict(**base, gap=None), x, y, models, count=4)
    if short:
        return
    for gap in (0, 4, 8):
        b = Band.interval(e, gap, e[-1])
        obs = {k: b.transform(v) for k, v in maps.items()}
        y = obs.pop(target)
        base = dict(setting=step_name, scope="full", target=target, metric="log", gap=gap)
        evaluate(cv, base, x, y, obs, count=4, cyclic=step_name == "main")


def subwindow(raw, step, extra):
    """Independent repeat within Oh A. A narrower common band allows both lock-in kernels."""
    x = NU[20:36]
    w = np.arange(-32, 33)/4
    b = Band.interval(w, 0., 8.)
    ans = {}
    for key, other in (("a", "d"), ("d", "a")):
        z = from_scan(raw[key], w, step, other)
        s = signal(raw[key], z, x, AXES[key])
        ans[key] = b.transform(s)
    evaluate(extra, dict(setting="main", scope="mini", target="d", metric="log", gap=0),
             x, ans["d"], {"a": ans["a"]}, count=4, cyclic=True)
    return contrast_stats(ans["d"], ans["a"])


def sections(raw, root, step):
    """The separate, higher-resolution scans 1g are in mV. Do not reuse their gain."""
    r = raw["b"]
    e = np.arange(-180, 181)*.05
    src = (operator(r["bias"], e, step, "g")@r["didv"]).T
    result = []
    for j, gate in enumerate((-19.8, -25.6), 1):
        w, z = np.loadtxt(root/f"fig1g_{j}").T
        y = operator(w, e, step, "b")@z
        a = linear_grid(r["gate"], [gate])[0][0]@src
        outside = abs(e) >= 4.
        design = np.column_stack([np.ones(len(e)), y])
        bias, gain = np.linalg.lstsq(design[outside], a[outside], rcond=None)[0]
        if gain <= 0:
            raise ArithmeticError("Unexpected contrast polarity")
        rms = np.linalg.norm((a-bias-gain*y)[~outside])/np.sqrt(sum(~outside))
        def dip(f):
            wing = (abs(e) >= 1.2) & (abs(e) <= 2.8+1.e-10)
            return (np.mean(f[wing])-np.mean(f[abs(e) <= .3+1.e-10]))/np.ptp(f)
        result.append(dict(gate=gate, correlation=np.corrcoef(y, a)[0, 1], gain=gain,
                           intercept=bias, inner_error=rms/np.ptp(a), dip_f=dip(a), dip_g=dip(y)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--sources", type=Path, default=Path("outputs/primary/stm"))
    p.add_argument("--banks", type=Path, nargs="+",
                   default=[Path("outputs/instruments"), Path("outputs/instruments6_quarter")])
    p.add_argument("--levels", nargs="+", default=["cpu", "quarter", "eighth", "device6_quarter"])
    p.add_argument("--step", type=float, default=.0125)
    args = p.parse_args()
    sources = verify(args.sources)
    check = compare(args.sources, sources)
    raw = read_stm(sources)
    raw["b"], raw["a"] = device_b(args.sources), raw.pop("oh")
    with np.load(data_path()/"experiment/oh2021/fig1d.npz", allow_pickle=False) as f:
        raw["d"] = {k: f[k] for k in ("bias", "gate", "didv")}
    x, e = NU[12:36], SETTINGS["main"].energy
    models = theory(e, args.step, x, sources, args.banks, args.levels)
    cv, bands, forecasts, extra, stats, coverage = [], [], [], [], [], []
    ks = ["low", "high", "a", "b"]
    proj = {k: from_scan(raw[k], e, args.step, "wab".replace(INSTRUMENT[k], "")) for k in ks}
    measured = {}
    for key in ks:
        measured[key] = signal(raw[key], proj[key], x, AXES[key])
    response = cross(args.step, [DEVICES[k] for k in "wab"])
    j = len(response[0])//2
    fwhm = 2*np.interp(.5*response[1][j], response[1][j:][::-1], response[0][j:][::-1])
    record(args.out, sources, step=args.step, devices=DEVICES, compare=check,
           fwhm=fwhm, axes=dict(settings()), grid=x.tolist(), band=e.tolist(), control=CONTROL)
    np.savez(args.out/"profiles.npz", x=x, e=e, **measured, **models)
    for name, axes in settings():
        obs = {}
        for k in ks:
            v0, scale = axes[k]
            gates = v0-scale*x
            support = (gates >= raw[k]["gate"][0]) & (gates <= raw[k]["gate"][-1])
            coverage.append(dict(setting=name, source=k, n=len(x), available=int(support.sum())))
            if support.all():
                obs[k] = signal(raw[k], proj[k], x, axes[k])
        if not all(k in obs for k in ks):
            print("Incomplete support", name, flush=True)
            continue
        b = Band.interval(e, 0., 28.)
        for target in (["b", "high", "low", "a"] if name == "main" else ["b"]):
            for k, u in obs.items():
                if k != target:
                    stats.append(dict(setting=name, target=target, source=k,
                                      **contrast_stats(b.transform(obs[target]), b.transform(u))))
            full = {**obs, **models}
            inner_tests(bands, cv, forecasts, x, e, full, target, name)
            sl = slice(2, -2)
            inner_tests(bands, cv, forecasts, x[sl], e, {k: v[sl] for k, v in full.items()},
                        target, name, short=True)
    stats.append(dict(setting="mini", target="d", source="a",
                      **subwindow(raw, args.step, extra)))
    for name, data in [("harmonic", bands), ("forecast", forecasts), ("transfer", cv+extra),
                       ("contrasts", stats), ("slices", sections(raw, args.sources, args.step)),
                       ("coverage", coverage)]:
        write_csv(args.out/(name+".csv"), data)
    finish(args.out)
    print("FWHM", fwhm, "sizes", len(bands), len(cv), len(forecasts))


if __name__ == "__main__":
    main()
