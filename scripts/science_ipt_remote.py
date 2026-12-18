"""Measure remote-band threshold shifts on Wong B. Report what survives controls and withheld gates."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import expit

from cascade_science.remote_bands import block_predictions, centered, curvature, extract, smooth
from science_ipt_observable_bank import fwhm
from science_ipt_qmc_data import finish, record
from science_ipt_runs import digest
from science_ipt_weights import write_csv
from science_ipt_wong_ab import panels

SETTINGS = {
    "slope": ("slope", 9., 16., 0., 0.), "profile": ("profile", 2.4, 16., 0., 0.),
    "near": ("slope", 6., 16., 0., 0.), "long": ("slope", 12., 16., 0., 0.),
    "longer": ("slope", 15., 16., 0., 0.), "thin": ("profile", 1.6, 16., 0., 0.),
    "thick": ("profile", 3.2, 16., 0., 0.), "wide": ("slope", 9., 22., 0., 0.),
    "tight": ("slope", 9., 12., 0., 0.), "shift": ("slope", 9., 16., 0., 3.),
    "shift_minus": ("slope", 9., 16., 0., -3.), "track": ("slope", 9., 16., .025, 0.),
    "smooth": ("slope", 9., 16., .1, 0.), "step_track": ("profile", 2.4, 16., .025, 0.)}
CAL = {"nominal": (0., 1.), "minus": (-.5, 1.), "plus": (.5, 1.),
       "long": (0., 1.03), "short": (0., .97)}
SEED = 3653524


def filling(g, mode="nominal"):
    offset, stretch = CAL[mode]
    return (g+1.1+offset)/(9.79*stretch)


def synthetic(g, w, variant):
    """Measure error in relative translations. No absolute edge is implied by the two detectors."""
    x = filling(g)
    shift = -6*x-5.*np.tanh(3*x)+1.8*np.cos(2*np.pi*x)
    width = np.full_like(x, 2.4)
    gain = np.ones_like(x)
    if variant in ("weak", "distortion", "differential"):
        gain = 1.-.91*np.exp(-((x-2.35)/.48)**2)
    if variant in ("distortion", "differential"):
        width += 1.55*np.sin(x*1.7)
    e = np.stack([57.+shift, -51.+shift])
    if variant == "differential":
        e[1] += 5*np.exp(-((x-2.95)/.23)**2)
    signal = np.zeros((len(g), len(w)))
    for i, d in enumerate((1, -1)):
        signal += (8*gain[:, None])*expit(d*(w-e[i, :, None])/width[:, None])
        if variant in ("weak", "distortion", "differential"):
            signal += 2.6*expit((d*(w-e[i, :, None])+12.)/1.6)
    signal += 3.5+.005*w[None, :]*np.sin(3*x[:, None])+.6*np.cos(x[:, None])
    signal += np.random.default_rng(SEED).normal(0., .07, signal.shape)
    return signal, e


def published(root, g, inputs):
    file = root/"wong_raster/fig3.csv"
    inputs[str(file)] = digest(file)
    with file.open(newline="") as f:
        a = list(csv.DictReader(f))
    old = np.array([float(r["gate"]) for r in a])
    ref = np.array([np.interp(g, old, [-float(r[k]) for r in a], left=np.nan, right=np.nan)
                    for k in ("plus", "minus")])
    ref[:, abs(filling(g)) < .15] = np.nan
    return ref


def measure(g, w, y, options, span=3.):
    x = filling(g)
    output = [extract(x, w, y, d, *options) for d in (1, -1)]
    grouped = np.stack([smooth(g, a.position, a.confidence, span) for a in output])
    return grouped, output


def metrics(tag, x, measured, ref):
    for d in (1, -1):
        take = (x*d >= .15) & (x*d <= 3.6)
        a, b = measured[:, take]
        u, v = ref[:, take]
        for k, cur, truth in [("plus", a, u), ("minus", b, v), ("width", a-b, u-v),
                              ("mean", (a+b)/2, (u+v)/2)]:
            valid = np.isfinite(cur)
            use = np.isfinite(cur-truth)
            z = cur[valid]
            g = x[take][valid]
            item = dict(**tag, side=d, key=k, n=int(valid.sum()), all=len(cur), match=int(use.sum()),
                        offset=None, span=None, rms=None, rms_linear=None, rmse_ref=None,
                        linear_ref=None, max_ref=None, slope=None)
            if len(z) >= 5:
                item.update(offset=z.mean(), span=np.ptp(z), rms=z.std(),
                            rms_linear=centered(g, z).std(), slope=np.polyfit(g, z, 1)[0])
            if use.sum() >= 5:
                delta = cur[use]-truth[use]
                item.update(rmse_ref=delta.std(), linear_ref=centered(x[take][use], delta).std(),
                            max_ref=max(abs(delta-delta.mean())))
            yield item


def features(tag, x, v):
    for k, z in [("plus", v[0]), ("minus", v[1]), ("width", v[0]-v[1]), ("mean", v.mean(0))]:
        for at in [-3, -2, -1, 1, 2, 3]:
            for h in [.2, .3, .4]:
                yield dict(**tag, key=k, nu=at, step=h, contrast=curvature(x, z, at, h))


def blocked(tag, x, values, smoothing, cap):
    for which in (0, 1):
        k = ("plus", "minus")[which]
        proxy = values[1-which]
        proxies = dict(common_constant=proxy, common_linear=proxy)
        for independent in [False, True]:
            for r in block_predictions(x, values[which], proxies, cap=cap,
                                       guard=.33 if smoothing else .055, independent=independent):
                yield dict(**tag, cap=cap, independent=independent, target=k, **r)


def run(args):
    sources = {}
    maps = panels(args.root/"primary/stm", sources)
    g = maps["a"]["gate"]
    valid = abs(filling(g)) <= 3.98
    w = maps["a"]["w"]
    if not (np.array_equal(g, maps["b"]["gate"]) and np.array_equal(w, maps["b"]["w"])):
        raise ValueError("Re-register the two field scans")
    g = g[valid]
    ref = published(args.root, g, sources)
    test = {t: (m["y"][valid], ref if t == "a" else ref*np.nan) for t, m in maps.items()}
    for v in ["rigid", "weak", "distortion", "differential"]:
        test[v] = synthetic(g, w, v)
    f = fwhm(6., .6)
    record(args.out, sources, settings=SETTINGS, calibration=CAL, synthetic_seed=SEED,
           instrument_kelvin=6., rms=.6, resolution=f, held_out=.6)
    points, curve, performance, summary = [], [], [], []
    for label, (signal, truth) in test.items():
        is_map = label in ("a", "b")
        settings = SETTINGS if is_map else {k: SETTINGS[k] for k in ["slope", "profile", "track", "step_track"]}
        for method, param in settings.items():
            for span in [0., 3.]:
                value, signals = measure(g, w, signal, param, span)
                goal = truth if is_map else np.array([smooth(g, q, np.isfinite(q), span) for q in truth])
                tag = dict(sample=label, detector=method, smooth=span)
                summary.extend(metrics(tag, filling(g), value, goal))
                for j, voltage in enumerate(g):
                    row = dict(**tag, gate=voltage, nu=filling(voltage))
                    for i, t in enumerate(("plus", "minus")):
                        r = signals[i]
                        row.update({t: value[i, j], t+"_raw": r.position[j], t+"_snr": r.snr[j],
                                    t+"_edge": r.edge[j], t+"_ok": r.confidence[j], t+"_ref": goal[i, j]})
                    points.append(row)
                for cal in CAL if is_map else ["nominal"]:
                    x = filling(g, cal)
                    family = dict(**tag, calibration=cal)
                    curve.extend(features(family, x, value))
                    if param[3] == 0. and (cal == "nominal" or method in ("slope", "profile")):
                        for bound in [3.6, 3.3]:
                            performance.extend(blocked(family, x, value, span, bound))
    for cal in CAL:
        t = dict(sample="authors", detector="raster", smooth=3., calibration=cal)
        x = filling(g, cal)
        curve.extend(features(t, x, ref))
        # Only analyze the two sides separately because the plotting offsets differ.
        for bound in [3.6, 3.3]:
            performance.extend(r for r in blocked(t, x, ref, 3., bound) if r["independent"])
    for key, table in [("points", points), ("contrast", curve), ("blocks", performance), ("summary", summary)]:
        write_csv(args.out/(key+".csv"), table)
    print(f, len(points), len(curve), len(performance))
    finish(args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("outputs"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
