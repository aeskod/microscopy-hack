"""Test complete spectra, filling differences, harmonics and charge-reflection asymmetry."""
import argparse
from pathlib import Path

import numpy as np

from cascade_science.cascade_signal import compare, describe
from cascade_science.periodic_spectra import (baselines, blocks, coefficients, harmonic_match,
                                              losses, normalized)
from cascade_science.qmc_spectra import contrast_stats
from cascade_science.tunnel_transfer import Band, profile
from science_ipt_impact import fetch
from science_ipt_observable_bank import ENERGY, NU
from science_ipt_qmc_data import checked, finish, record, read_stm
from science_ipt_runs import CONTROL
from science_ipt_stm_predict import PRIMARY, SETTINGS, sampling, state_bank
from science_ipt_tunnel_transfer import observed
from science_ipt_weights import write_csv

REGIONS = {"full": (2, 38, 6), "short": (2, 26, 4), "core": (4, 35, 5)}


def ipt(files, levels, names, opt):
    """At fixed model parameters. Both signs by the imposed particle-hole symmetry."""
    op, _ = sampling(ENERGY, opt, oh=False)
    bank = {}
    i = names.index(CONTROL)
    for level in levels:
        v, valid, margin, present = state_bank([files[level][i]], np.arange(len(NU)))
        if not present.all():
            raise ValueError(f"Incomplete reference {level}")
        for ch, u in [("fc", v.sum(axis=2)), ("f", v[:, :, 0])]:
            data = u[0]@op.T
            bank[f"{level}_{ch}"] = dict(e=data, h=data, ge=~valid[0], gh=~valid[0],
                                          reflected=True)
    return bank


def crippa(path, opt, group, axis):
    with np.load(path/f"local{group}.npz", allow_pickle=False) as z:
        if not (np.array_equal(z["grid"], NU) and np.array_equal(z["w"], opt.energy)
                and int(z["label"]) == group):
            raise ValueError("Mismatched grid or map")
        return dict(e=z[f"e_{axis}"], h=z[f"h_{axis}"], ge=z[f"gap_e_{axis}"] > .16,
                    gh=z[f"gap_h_{axis}"] > .16, reflected=bool(z["reflected"]))


def regions(n, count):
    if n % count:
        # The 31-point central region is only a descriptive sensitivity test.
        return
    for i, (train, test) in enumerate(blocks(n, count=count)):
        yield str(i), train, test
    yield "all", np.arange(n), np.arange(n)


def log_fit(y, x, u, nu, train, degree):
    """Fit on (y, x) only. Replace x by u on transfer, keeping the training response."""
    trend, residual, gain, _, _ = profile(nu, y, x[None], train, degree)
    delta = residual[0]+(u-x)
    return trend, delta, gain[0]


def fits(y, x, u, nu, train, metric):
    yield "direct", 1., u
    for degree in ([2] if metric == "normalized" else [0, 2]):
        a, b, g = log_fit(y, x, u, nu, train, degree)
        if metric == "log":
            yield f"static{degree}", 1., a+b
        yield f"add{degree}", g, a+g*b


def forecasts(out, base, nu, bank, exp, w, count, gap):
    band = Band.interval(w, gap, w[-1])
    for metric in (["log"] if gap else ["normalized", "log"]):
        def transform(a):
            return normalized(a, w) if metric == "normalized" else band.transform(a)

        truth = {k: transform(t) for k, t in exp.items()
                 if metric == "normalized" or np.all(t[:, band.keep] > 0)}
        models = {k: {s: transform(t[s]) for s in "eh"} for k, t in bank.items()}
        for fold, train, test in regions(len(nu), count):
            for label, y in truth.items():
                if fold != "all" and label != PRIMARY:
                    continue
                s = label[-1]
                row = dict(**base, gap=gap, target=label, metric=metric, fold=fold)

                def score(name, key, estimate, amp, missing=None):
                    out.append(dict(**row, name=name, method=key, gain=amp, flagged=missing,
                                    **losses(y, estimate, test, nu)))

                for key, pred in baselines(nu, truth[PRIMARY], train).items():
                    score("data", key, pred, None)
                for name, cand in models.items():
                    flagged = int(np.sum(bank[name]["g"+s][test]))
                    for key, amp, estimate in fits(truth[PRIMARY], cand["e"], cand[s], nu,
                                                    train, metric):
                        score(name, key, estimate, amp, flagged)


def diagnose(out, transport, base, nu, bank, exp, w):
    b = Band.interval(w, 0., w[-1])
    for device, y in exp.items():
        if np.min(y) <= 0:
            continue
        truth = describe(w, y, width=w[-1])
        s = device[-1]
        for name, item in bank.items():
            flag, x = item["g"+s], item[s]
            row = dict(**base, target=device, name=name, flagged=int(flag.sum()),
                       reflected=item["reflected"])
            shape = describe(w, x, width=w[-1])
            pair = compare(truth, shape)
            for i, v in enumerate(nu):
                transport.append(dict(**row, x=v, usable=not flag[i],
                                      observed_width=truth.width[i], model_width=shape.width[i],
                                      w1=pair["transport"][i], width=pair["width"][i],
                                      center=pair["central"][i], centroid=pair["centroid"][i]))
            for metric in ("log", "normalized"):
                def coef(a):
                    z = b.transform(a) if metric == "log" else normalized(a, w)
                    return coefficients(z, nu)
                target = coef(y)
                model = coef(x)
                for lo, hi in [(-28, 28), (4, 22), (-22, -4), (-4, 4)]:
                    use = (w >= lo) & (w <= hi)
                    out.append(dict(**row, metric=metric, lo=lo, hi=hi,
                                    **harmonic_match(target[:, use], model[:, use])))


def contrasts(stats, forecast, base, nu, bank, exp, w, count, gap):
    b = Band.interval(w, gap, w[-1])
    obs = {k: b.transform(v) for k, v in exp.items() if np.all(v[:, b.keep] > 0)}
    models = {k: b.transform(t["h"])-b.transform(t["e"]) for k, t in bank.items()
              if not t["reflected"]}
    pairs = [("low_e", "low_h"), ("low_e", "high_h"), ("oh_e", "oh_h"), ("low_h", "high_h")]
    for a, h in pairs:
        if a not in obs or h not in obs:
            continue
        y = obs[h]-obs[a]
        row = dict(**base, gap=gap, left=a, right=h)
        for k, x in {"same": np.zeros_like(y), **models}.items():
            stats.append(dict(**row, name=k, **contrast_stats(y, x)))
        if a == "low_h":
            continue
        for fold, train, test in regions(len(nu), count):
            if fold == "all" and h == "low_h":
                continue
            source = obs["low_h"]-obs["low_e"] if fold == "all" else y
            reference = obs["low_h"] if fold == "all" else obs[h]

            def add(name, method, pred, scale=None):
                forecast.append(dict(**row, fold=fold, name=name, method=method, scale=scale,
                                     **losses(obs[h], pred, test, nu)))

            for k, z in baselines(nu, source, train).items():
                add("reflect", k, obs[a]+z)
            for k, z in baselines(nu, reference, train).items():
                add("hole", k, z)
            add("reflect", "zero", obs[a])
            for k, x in models.items():
                for deg in (0, 2):
                    trend, delta, gain = log_fit(source, x, x, nu, train, deg)
                    add(k, f"raw{deg}", obs[a]+trend+delta, 1.)
                    add(k, f"fit{deg}", obs[a]+trend+gain*delta, gain)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--qmc", type=Path, default=Path("outputs/qmc_bank"))
    p.add_argument("--banks", type=Path, nargs="+",
                   default=[Path("outputs/instruments"), Path("outputs/instruments6_quarter")])
    p.add_argument("--levels", nargs="+", default=["cpu", "quarter", "narrow", "device6_quarter"])
    p.add_argument("--settings", nargs="+", choices=SETTINGS, default=["main", "oh35"])
    p.add_argument("--axes", nargs="+", choices=["nominal", "integral"], default=["nominal", "integral"])
    args = p.parse_args()
    names, _, files, sources = fetch(args.banks)
    raw = read_stm(sources)
    checked(args.qmc, sources)
    ref = ipt(files, args.levels, names, SETTINGS["main"])
    record(args.out, sources, regions=REGIONS, levels=args.levels, axes=args.axes,
           control=CONTROL, settings={k: vars(SETTINGS[k]) for k in args.settings},
           grid=NU.tolist(), response="K6 K0.25", max_gap=.16)
    cv, detail, bands, stat, pred = [], [], [], [], []
    for key in args.settings:
        opt = SETTINGS[key]
        if opt.width != 28 or opt.step != .025 or opt.background is not None:
            raise ValueError("Use the common response grid and measured background")
        for region, (lo, high, count) in REGIONS.items():
            at = slice(lo, high)
            nu = NU[at]
            truth = observed(nu, opt, raw)
            groups = [1, 2, 3]+([5, 6] if region == "short" else [])
            for axis in args.axes:
                data = {f"qmc{g}": crippa(args.qmc, opt, g, axis) for g in groups
                        if axis == "nominal" or g != 1}
                if axis == "nominal":
                    data.update(ref)
                bank = {k: {s: v[at] if s != "reflected" else v for s, v in q.items()}
                        for k, q in data.items()}
                if any(not np.isfinite([v["e"], v["h"]]).all() for v in bank.values()):
                    raise ValueError("A model does not cover the full region")
                base = dict(setting=key, region=region, axis=axis)
                w = opt.energy
                if key == "main" and region != "core":
                    diagnose(bands, detail, base, nu, bank, truth, w)
                for gap in (0, 4, 8):
                    if region != "core" and (key in ("main", "oh35") or not gap):
                        forecasts(cv, base, nu, bank, truth, w, count, gap)
                    contrasts(stat, pred, base, nu, bank, truth, w, count, gap)
            print(key, region, len(cv), len(pred), flush=True)
    for k, entries in [("forecast", cv), ("harmonic", bands), ("profiles", detail),
                       ("asymmetry", stat), ("mirror", pred)]:
        if entries:
            write_csv(args.out/(k+".csv"), entries)
    finish(args.out)


if __name__ == "__main__":
    main()
