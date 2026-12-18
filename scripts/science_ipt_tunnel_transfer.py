"""Profile the tunneling response using only the training gates of Wong A."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from cascade_science.tunnel_transfer import Band, gaussian_rows, profile
from cascade_science.periodic_spectra import baselines, losses, coefficients, harmonic_match
from science_ipt_impact import fetch
from science_ipt_observable_bank import NU, ENERGY
from science_ipt_runs import CONTROL, prepare, data_path, digest, json_dump
from science_ipt_stm_predict import (SOURCES, PRIMARY, SETTINGS, partitions, sampling,
                                     targets, state_bank)
from science_ipt_weights import write_csv


@dataclass(frozen=True)
class Probe:
    en: float = 0.
    filling: float = 0.
    tip: float = 0.
    offset: float = 0.
    slope: float = 1.


PROBES = [Probe(), Probe(1.5, .06), Probe(3., .12), Probe(3., 0.),
          Probe(0., .12), Probe(3., .12, .004), Probe(3., .12, -.004),
          Probe(3., .12, 0., -1.5, .96), Probe(3., .12, 0., 1.5, 1.04)]
CHANNEL = dict(f=(1., 0.), mix=(1., .1), high=(1., .3), both=(1., 3.), c=(0., 1.))


def observed(q, opt, raw):
    y, _ = targets(q, opt, raw)
    # Undo square-root quadrature weights. Band.transform removes the row scale.
    root = Band.interval(opt.energy, 0, opt.width).root
    return {k: z/root for k, z in y.items()}


def response(data, opt, q, probe):
    op, _ = sampling((ENERGY-probe.offset)/probe.slope, opt, oh=False)
    if probe.en:
        op = gaussian_filter1d(op, probe.en/(ENERGY[1]-ENERGY[0]), axis=-1)
    dual = data@op.T
    pc, lost = gaussian_rows(NU, q[:, None]+probe.tip*opt.energy, probe.filling)
    # The input is already convolved with K_6 before interpolation to the finer grid.
    p = pc.transpose(1, 0, 2)
    g = np.einsum("etu,muae->mtae", p, dual, optimize=True)
    used = pc.max(axis=1) > 1.e-8
    return g, used, lost.max()


def comparison(y, pred, band, test, nu):
    z = losses(y, pred, test, nu)
    a = losses(band.arithmetic(y), band.arithmetic(pred), test, nu)
    return {**z, "arithmetic": a["shape"], "ajump": a["delta"]}


def evaluate(row, pred, truth, band, test, nu, out):
    for label, obs in truth.items():
        if row["fold"] != "transfer" and label != PRIMARY:
            continue
        out.append(dict(**row, target=label, **comparison(obs, pred, band, test, nu)))


def spectra(data, opt, nu, settings):
    for i, probe in enumerate(PROBES):
        signal, used, lost = response(data, opt, nu, probe)
        for key, (f, c) in CHANNEL.items():
            if settings == "reduced" and key not in ("f", "mix", "c"):
                continue
            current = f*signal[:, :, 0]+c*signal[:, :, 1]
            yield i, key, 0., current, used, lost
            if settings == "full" and i in (0, 2) and key in ("f", "mix"):
                mean = np.trapezoid(current, opt.energy, axis=-1)/(2*opt.width)
                for h in (.5, 3.):
                    yield i, key, h, current+h*mean[..., None], used, lost


def solve(out, names, params, nu, truth, level, inputs, opt, key, mode, gaps):
    data, ok, _, present = inputs
    if not np.all(present):
        raise ValueError("Must use complete nominal grid")
    folds = list(partitions(np.ones(len(nu), bool)))
    templates = {}
    for gap in gaps:
        band = Band.interval(opt.energy, gap, opt.width)
        y = {k: band.transform(v) for k, v in truth.items() if np.min(v[:, band.keep]) > 0}
        if PRIMARY not in y:
            raise ValueError("Training scan has a non-positive pixel")
        templates[gap] = (band, y)
        if level == "data":
            for fold, tr, te in folds:
                for method, pred in baselines(nu, y[PRIMARY], tr).items():
                    row = dict(setting=key, level=level, gap=gap, fold=fold, method=method,
                               pool="base", probe=-1, channel="", flat=0., missing=None, name="",
                               gain=None, loss_train=None, verified=None, support=None)
                    evaluate(row, pred, y, band, te, nu, out)
    if level == "data":
        return
    best = {}
    free = np.ones(len(names), bool)
    fixed = np.array(names) == CONTROL
    for probe, channel, flat, signal, support, lost in spectra(data, opt, nu, mode):
        levels = [("free", free), ("known", params[:, 0] == 1.06)]
        if probe == 0 and channel == "f" and flat == 0:
            levels += [("simple", free), ("control", fixed)]
        for gap, (band, y) in templates.items():
            x = band.transform(signal)
            for fold, tr, te in folds:
                for degree in (0, 2):
                    trend, delta, gain, one, reg = profile(nu, y[PRIMARY], x, tr, degree)
                    for method, score in ((f"static{degree}", one), (f"power{degree}", reg)):
                        for name, pool in levels:
                            i = int(np.argmin(np.where(pool, score, np.inf)))
                            identity = gap, fold, method, name
                            if identity in best and best[identity][0] <= score[i]:
                                continue
                            a = float(gain[i]) if method.startswith("power") else 1.
                            mask = support[te].any(axis=0)
                            row = dict(setting=key, level=level, gap=gap, fold=fold, method=method,
                                       pool=name, probe=probe, channel=channel, flat=flat,
                                       missing=lost, name=names[i], gain=a, loss_train=score[i],
                                       verified=int(sum(ok[i, mask])), support=int(sum(mask)))
                            best[identity] = score[i], row, trend+a*delta[i], te
    for (gap, *_), (_, row, pred, te) in best.items():
        band, y = templates[gap]
        evaluate(row, pred, y, band, te, nu, out)


def harmonics(out, nu, opt, truth, level, inputs, names, key):
    data, _, _, _ = inputs
    if level == "data":
        labels = [k for k, v in truth.items() if np.min(v) > 0]
        signal = np.stack([truth[k] for k in labels])
    else:
        labels = names
        signal = response(data, opt, nu, PROBES[0])[0][:, :, 0, :]
    w = opt.energy
    b = Band.interval(w, 0., opt.width)
    for metric in ("normalized", "log"):
        def form(v):
            return b.transform(v) if metric == "log" else b.arithmetic(b.transform(v))
        h = coefficients(form(signal), nu)
        target = coefficients(form(truth[PRIMARY]), nu)
        for lo, hi in [(-4, 4), (4, 22), (8, 22), (-22, -4), (-22, -8), (-28, 28)]:
            keep = (w >= lo) & (w <= hi)
            for label, pair in zip(labels, h, strict=True):
                amp = np.linalg.norm(pair[:, keep], axis=0)
                out.append(dict(setting=key, metric=metric, level=level, label=label, lo=lo, hi=hi,
                                peak=w[keep][amp.argmax()],
                                **harmonic_match(target[:, keep], pair[:, keep])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--banks", nargs="+", type=Path, default=[Path("outputs/instruments")])
    p.add_argument("--levels", nargs="+", default=["cpu", "fp64", "quarter", "narrow"])
    p.add_argument("--settings", nargs="+", choices=[k for k, o in SETTINGS.items()
                   if o.width == 28 and o.mix == 0. and o.background is None], default=["main"])
    p.add_argument("--gaps", nargs="+", type=int, default=[0, 4, 8])
    p.add_argument("--mode", choices=["full", "reduced"], default="full")
    a = p.parse_args()
    names, params, files, sources = fetch(a.banks)
    raw = {}
    for key, rel in SOURCES.items():
        file = data_path()/"experiment"/rel
        sources[rel] = digest(file)
        with np.load(file, allow_pickle=False) as f:
            raw[key] = {k: f[k] for k in ("gate", "bias", "didv")}
    nu = NU[2:38]
    prepare(a.out, sources=sources, nu=nu.tolist(), levels=a.levels, seed=None,
            settings={k: vars(SETTINGS[k]) for k in a.settings}, channels=CHANNEL,
            probes=[vars(p) for p in PROBES], mode=a.mode, gaps=a.gaps)
    table, diag, pixels = [], [], []
    for level in a.levels:
        inputs = state_bank(files[level], np.arange(len(NU)))
        for key in a.settings:
            opt = SETTINGS[key]
            y = observed(nu, opt, raw)
            if level == a.levels[0]:
                for scan, arr in y.items():
                    for gap in sorted(set(a.gaps+[0])):
                        vals = arr[:, abs(opt.energy) >= gap]
                        pixels.append(dict(setting=key, target=scan, gap=gap, minimum=vals.min(),
                                           nonpositive=int((vals <= 0).sum())))
                solve(table, names, params, nu, y, "data", inputs, opt, key, a.mode, a.gaps)
                harmonics(diag, nu, opt, y, "data", inputs, names, key)
            solve(table, names, params, nu, y, level, inputs, opt, key, a.mode, a.gaps)
            harmonics(diag, nu, opt, y, level, inputs, names, key)
            print(level, key, len(table), flush=True)
    write_csv(a.out/"pixels.csv", pixels)
    write_csv(a.out/"transfer.csv", table)
    write_csv(a.out/"bands.csv", diag)
    json_dump(a.out/"digest.json", {p.name: digest(p) for p in sorted(a.out.glob("*.csv"))})


if __name__ == "__main__":
    main()
