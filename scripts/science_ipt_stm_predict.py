"""Blocked STM predictions, transport to another side/device and filling harmonics."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

from cascade_science.periodic_spectra import (
    baselines, blocks, coefficients, forecasts, harmonic_match, losses, normalized,
)
from science_ipt_impact import fetch
from science_ipt_observable_bank import ENERGY, NU
from science_ipt_runs import CONTROL, data_path, digest, json_dump, prepare
from science_ipt_stm import kernel
from science_ipt_weights import write_csv

SOURCES = {
    "low": "wong2020/fig1c_low_res.npz",
    "high": "wong2020/fig1c_high_res.npz",
    "oh": "oh2021/fig1c.npz",
}
FILES = {"low_e": ("low", 1), "low_h": ("low", -1), "high_h": ("high", -1),
         "oh_e": ("oh", 1), "oh_h": ("oh", -1)}
PRIMARY = "low_e"


@dataclass(frozen=True)
class Settings:
    width: int = 28
    mix: float = 0.
    background: float | None = None
    offset: float = 0.
    stretch: float = 1.
    step: float = .025
    oh_origin: float = 3.7

    @property
    def energy(self):
        return np.arange(-2*self.width, 2*self.width+1)*.5


SETTINGS = dict(main=Settings(), mix=Settings(mix=.1), inner=Settings(width=20),
                floor=Settings(background=.05), fine=Settings(step=.0125),
                oh35=Settings(oh_origin=3.5))
for delta in (-.5, 0., .5):
    for scale in (.97, 1., 1.03):
        if delta != 0. or scale != 1.:
            SETTINGS[f"gate_{delta:+.1f}_{scale:.2f}"] = Settings(offset=delta, stretch=scale)


def sampling(w, opt, *, oh):
    """Cross-convolution. Apply K6 to Oh and K0.25 to Wong and the K6 model."""
    w = np.asarray(w, float)
    temp, rms = (6., 1.) if oh else (.25, .5)
    k = kernel(opt.step, temp, rms, nodes=192)
    z = np.arange(-len(k)//2+1, len(k)//2+1)*opt.step
    if len(k) != len(z) or not np.allclose(k, k[::-1]):
        raise ValueError("Kernel must be centered")
    # Oh has data only through +39.5 mV. Fix a symmetric support before either reflection.
    keep = abs(z) <= 11.25
    omitted = float(k[~keep].sum())
    if omitted >= 2.e-8:
        raise ValueError("Response missing near the band edge")
    z, k = z[keep], k[keep]/k[keep].sum()
    energy = opt.energy
    b = energy[:, None]+z
    if w[0] > b.min() or w[-1] < b.max() or not np.all(np.diff(w) > 0):
        raise ValueError("Need additional data outside the analysis window")
    i = np.clip(np.searchsorted(w, b), 1, len(w)-1)
    a = (b-w[i-1])/(w[i]-w[i-1])
    op = np.zeros((len(energy), len(w)))
    row = np.arange(len(energy))[:, None]
    np.add.at(op, (row, i-1), k*(1-a))
    np.add.at(op, (row, i), k*a)
    if not (np.allclose(op.sum(axis=1), 1., atol=2.e-13, rtol=0) and
            np.allclose(op@w, energy, atol=5.e-12, rtol=0)):
        raise ArithmeticError("Energy response failed constant or affine reproduction")
    return op, omitted


def targets(nu, opt, raw):
    result, summary = {}, []
    for label, (key, sign) in FILES.items():
        src = raw[key]
        oh = key == "oh"
        center, scale = (opt.oh_origin, 12.12) if oh else (.7, 9.48)
        gates = center+opt.offset+sign*scale*opt.stretch*nu
        obs = interp1d(src["gate"], src["didv"], axis=-1, bounds_error=True)(gates)
        w = src["bias"]
        if sign == -1:
            w, obs = -w[::-1], obs[::-1]
        op, omitted = sampling(w, opt, oh=oh)
        value = obs.T@op.T
        result[label] = normalized(value, opt.energy, background=opt.background)
        summary.append(dict(device=label, min_value=value.min(),
                            min_integral=np.min(np.trapezoid(value, opt.energy, axis=-1)),
                            negative=int((value < 0).sum()), omitted=omitted))
    return result, summary


def state_bank(files, at):
    data, valid, margin, known = [], [], [], []
    for file in files:
        with np.load(file, allow_pickle=False) as f:
            if not (np.array_equal(f["nu"], NU) and np.array_equal(f["w"], ENERGY)
                    and str(f["model"]) == file.stem and str(f["level"]) == file.parent.name):
                raise ValueError(f"Wrong key {file}")
            data.append(f["p6"][at])
            valid.append(f["verified"][at])
            margin.append(f["margin"][at])
            known.append(f["present"][at])
    return np.stack(data), np.array(valid), np.array(margin), np.array(known)


def models(data, opt):
    op, _ = sampling(ENERGY, opt, oh=False)
    values = (data[:, :, 0]+opt.mix*data[:, :, 1])@op.T
    return normalized(values, opt.energy, background=opt.background)


def partitions(use):
    index = np.arange(len(use))[use]
    for fold, (train, test) in enumerate(blocks(len(use))):
        tr, te = np.flatnonzero(np.isin(index, train)), np.flatnonzero(np.isin(index, test))
        if len(te) < 1:
            raise ValueError("Missing whole test fold")
        yield str(fold), tr, te
    yield "transfer", np.arange(len(index)), np.arange(len(index))


def evaluate(row, pred, truth, nu, test, ok, margin, train, table):
    for label, y in truth.items():
        if row["fold"] != "transfer" and label != PRIMARY:
            continue
        q = losses(y, pred, test, nu)
        if row["fold"] == "transfer":
            q.update(harmonic_match(coefficients(y, nu), coefficients(pred, nu)))
        else:
            q.update({k: None for k in ("data_amplitude", "amplitude", "phase_lag",
                                        "cosine", "rotated", "explained")})
        a = {} if ok is None else dict(ok_train=int(sum(ok[train])), ok_test=int(sum(ok[test])),
                                        invalid_pair=int(np.sum(ok[test] & (margin[test] < -1.e-5))))
        table.append(dict(row, device=label, training=len(train), ok_train=a.get("ok_train"),
                          ok_test=a.get("ok_test"), invalid_pair=a.get("invalid_pair"), **q))


def simple(truth, nu, use, setting, table, calibration):
    y = truth[PRIMARY]
    for name, obs in truth.items():
        calibration.append(dict(setting=setting, name=name, level="data",
                                **harmonic_match(coefficients(obs, nu), coefficients(y, nu))))
    for fold, train, test in partitions(use):
        for key, pred in baselines(nu, y, train).items():
            row = dict(setting=setting, level="data", fold=fold, method=key, pool="base",
                       winner="", gain=None, loss_train=None, candidates=0)
            evaluate(row, pred, truth, nu, test, None, None, train, table)


def fit(truth, nu, use, bank, level, names, params, setting, ok, margin,
        table, ranking, diagnostics):
    pools = dict(free=np.ones(len(bank), bool), known=params[:, 0] == 1.06,
                 control=np.array(names) == CONTROL)
    if ok is not None and ok.all(axis=1).any():
        pools["complete"] = ok.all(axis=1)
    y = truth[PRIMARY]
    hy = coefficients(y, nu)
    for name, h in zip(names, coefficients(bank, nu), strict=True):
        diagnostics.append(dict(setting=setting, name=name, level=level, **harmonic_match(hy, h)))
    for fold, train, test in partitions(use):
        for method, family in forecasts(nu, y, bank, train).items():
            if fold == "transfer":
                for i, name in enumerate(names):
                    ranking.append(dict(setting=setting, level=level, method=method, name=name,
                                        loss=family.score[i], gain=family.gain[i],
                                        ok=int(sum(ok[i])) if ok is not None else None))
            for key, pool in pools.items():
                i = int(np.argmin(np.where(pool, family.score, np.inf)))
                row = dict(setting=setting, level=level, fold=fold, method=method, pool=key,
                           winner=names[i], gain=family.gain[i], loss_train=family.score[i],
                           candidates=int(sum(pool)))
                certify = ok is not None and (method != "addition" or family.gain[i] > 0.)
                evaluate(row, family.prediction[i], truth, nu, test,
                         ok[i] if certify else None, margin[i], train, table)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--banks", nargs="+", type=Path, default=[Path("outputs/instruments")])
    p.add_argument("--levels", nargs="+", default=["cpu", "fp64", "hybrid", "quarter",
                                                   "eighth", "reduced", "narrow"])
    p.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    args = p.parse_args()
    names, params, files, sources = fetch(args.banks)
    raw = {}
    for key, rel in SOURCES.items():
        file = data_path()/"experiment"/rel
        sources[rel] = digest(file)
        with np.load(file, allow_pickle=False) as f:
            raw[key] = {k: f[k] for k in ("gate", "bias", "didv")}
    at = np.arange(2, 38)
    saved = {level: state_bank(files[level], at) for level in args.levels}
    use = np.logical_and.reduce([r[3].all(axis=0) for r in saved.values()])
    nu = NU[at][use]
    if len(nu) < 28:
        raise ValueError("Too few full-support points for the primary comparison")
    prepare(args.out, sources=sources, nu=nu.tolist(), levels=args.levels, seed=None,
            settings={k: vars(SETTINGS[k]) for k in args.settings}, training=PRIMARY)
    table, raw_stats, ranking, diagnostics = [], [], [], []
    for key in args.settings:
        opt = SETTINGS[key]
        truth, stats = targets(nu, opt, raw)
        raw_stats.extend(dict(setting=key, **v) for v in stats)
        simple(truth, nu, use, key, table, diagnostics)
        for level, (data, ok, margin, _) in saved.items():
            bank = models(data[:, use], opt)
            valid = ok[:, use] if level != "archive" else None
            fit(truth, nu, use, bank, level, names, params, key, valid, margin[:, use],
                table, ranking, diagnostics)
        print(key, len(nu), len(table), flush=True)
    for name, rows in (("forecast", table), ("validation", raw_stats),
                       ("ranking", ranking), ("harmonic", diagnostics)):
        write_csv(args.out/(name+".csv"), rows)
    json_dump(args.out/"digest.json", {p.name: digest(p) for p in sorted(args.out.glob("*.csv"))})


if __name__ == "__main__":
    main()
