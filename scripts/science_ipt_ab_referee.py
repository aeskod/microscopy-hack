"""Stress tests of the remote-band common shift and ED5 axes in Wong B."""

import argparse
import csv
from hashlib import md5, sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import gaussian_filter1d, map_coordinates, uniform_filter1d
from scipy.optimize import brentq, least_squares, linprog
from scipy.spatial import cKDTree


C = 9.79  # V per unit filling in the organizer metadata for Fig. 3a.
V0 = -1.1
COLORS = ((241, 106, 121), (73, 192, 177))
REGIONS = {"electrons": (.85, 3.35), "holes": (-3.35, -.85)}
ED_KEYS = ("ext_fig_5c", "ext_fig_5d")
PAPER = "a85f8e65cf24b0514a0441634e178dcda5b453f454ed98d97da016ec758c7994"


def resolution():
    """Thermal derivative convolved with the first-harmonic lock-in kernel."""
    kt = 6 * .08617333262
    amplitude = np.sqrt(2) * .6
    t = np.linspace(-np.pi / 2, np.pi / 2, 2001)
    shifts = amplitude * np.sin(t)
    weights = 2 / np.pi * np.cos(t) ** 2

    def kernel(x):
        return np.trapezoid(weights / (4 * kt * np.cosh((x - shifts) / (2 * kt)) ** 2), t)

    return float(2 * brentq(lambda x: kernel(x) - kernel(0) / 2, 0, 5))


def taper(values, step, width):
    samples = 2 * round(width / (2 * step)) + 1
    return uniform_filter1d(values, samples, axis=0, mode="nearest")


def interp(x, y, query, max_gap=np.inf):
    valid = np.isfinite(y)
    x, y = x[valid], y[valid]
    indices = np.clip(np.searchsorted(x, query), 1, len(x) - 1)
    ans = np.interp(query, x, y, left=np.nan, right=np.nan)
    return np.where(x[indices] - x[indices - 1] <= max_gap, ans, np.nan)


def contrast(x, values, center, h):
    endpoints = interp(x, values, np.array([center - h, center, center + h]))
    return float(endpoints[1] - .5 * (endpoints[0] + endpoints[2]))


def mismatch(x, plus, minus, *, center=3, h=.30, holdout=False):
    """Fit W=E+-E- without a mu model and test a local affine-invariant contrast."""
    valid = np.isfinite(plus) & np.isfinite(minus)
    x, plus, minus = x[valid], plus[valid], minus[valid]
    if len(x) < 6:
        raise ValueError("Too little simultaneous coverage for two onsets")
    w = plus - minus
    a = np.column_stack([x, np.ones(len(x))])
    fitted = a @ np.linalg.lstsq(a, w, rcond=None)[0]
    resid = w - fitted
    design = np.vstack((np.column_stack([a, -np.ones(len(x))]), np.column_stack([-a, -np.ones(len(x))])))
    minimax = linprog([0, 0, 1], A_ub=design, b_ub=np.r_[w, -w], bounds=[(None, None)] * 2 + [(0, None)])
    if not minimax.success:
        raise RuntimeError(minimax.message)
    cp, cm = (contrast(x, values, center, h) for values in (plus, minus))
    low, high = int(np.argmin(w)), int(np.argmax(w))
    result = dict(n=len(x), nu_first=float(x[0]), nu_last=float(x[-1]), ptp=float(np.ptp(w)),
                  nu_min=float(x[low]), nu_max=float(x[high]), constant_rms=float(np.std(w)),
                  affine_rms=float(np.sqrt(np.mean(resid ** 2))), affine_max=float(np.max(abs(resid))),
                  affine_minimax=float(minimax.fun), pair_fit_rms=float(np.sqrt(np.mean(resid ** 2)) / 2),
                  contrast_plus=cp, contrast_minus=cm, contrast_difference=cp - cm)
    if holdout:
        test = abs(x - center) <= .37
        if np.count_nonzero(~test) >= 3 and np.count_nonzero(test) >= 3:
            b = a @ np.linalg.lstsq(a[~test], w[~test], rcond=None)[0]
            t = w[test] - b[test]
            result.update(heldout_n=int(test.sum()), heldout_affine_rms=float(np.sqrt(np.mean(t ** 2))),
                          heldout_affine_max=float(np.max(abs(t))))
        # The broader holdout reaches the boundary of the study range. Make
        # an explicit two-sided test for comparison with local interpolation.
        test = abs(x - center) <= .25
        train = ~test
        if np.count_nonzero(test) >= 3 and x[train].min() < x[test].min() < x[test].max() < x[train].max():
            b = a @ np.linalg.lstsq(a[train], w[train], rcond=None)[0]
            result["bracketed_affine_rms"] = float(np.sqrt(np.mean((w[test] - b[test]) ** 2)))
            for label, values in (("plus", plus), ("minus", minus)):
                baseline = interp(x[train], values[train], x[test])
                result[f"bracketed_interpolate_{label}_rms"] = float(np.sqrt(np.mean((values[test] - baseline) ** 2)))
    return result


def high_field(image, pixels):
    """Find the lower ink group where two pink/teal curves are visibly separated."""
    y0, scale = 207.5, -3.4
    out = np.full((len(pixels), 2), np.nan)
    for row, x in enumerate(pixels):
        if x < 1030:
            continue
        for band, color in enumerate(COLORS):
            ink = np.flatnonzero(np.all(image[39:212, x] == color, axis=1)) + 39
            if len(ink) and ink[-1] - ink[0] >= 8:
                lower = ink[ink >= ink[-1]-4]
                out[row, band] = -(lower.mean() - y0) / scale
    return out


def published(root, images):
    rows = np.genfromtxt(root / "wong_raster/fig3.csv", delimiter=",", names=True)
    x = rows["nu"]
    v = rows["gate"]
    step = float(np.median(np.diff(v)))
    edges = -np.column_stack([rows["plus"], rows["minus"]])
    dots = high_field(images[26], rows["x"].astype(int))
    trials = []
    for region, (start, stop) in REGIONS.items():
        grid = np.arange(start, stop + .001, .025)
        # Each plotted half was offset independently. Keep the smoothing within that half.
        half = (x > 0) if region == "electrons" else (x < 0)
        source = x[half]
        center = 3 if region == "electrons" else -3
        for smooth in (0, 3, 6):
            filtered = taper(edges[half], step, smooth)
            for shift in np.arange(-3., 3.01, .5):
                q = np.column_stack([
                    interp(source, filtered[:, 0], grid),
                    interp(source, filtered[:, 1], grid + shift / C),
                ])
                trials.append(dict(region=region, width_v=smooth, shift_minus_v=shift,
                                   **mismatch(grid, *q.T, center=center, holdout=True)))
    grid = np.arange(.85, 3.351, .025)
    solid = [interp(x, col, grid) for col in edges.T]
    dash = [interp(x, col, grid, max_gap=.15) for col in dots.T]
    field = {name: mismatch(grid, p, m, holdout=True)
             for name, (p, m) in {"zero": solid, "9T": dash, "plus_zero_mixed": (solid[0], dash[1]),
                                   "minus_zero_mixed": (dash[0], solid[1]), "swapped_labels": solid[::-1]}.items()}
    gatecal = {}
    for dv in (-.5, 0., .5):
        for multiplier in (.98, 1., 1.02):
            nu = (v - V0 - dv) / (C * multiplier)
            gatecal[f"{dv:+.1f} V, {multiplier:.2f}"] = mismatch(
                grid, *(interp(nu, col, grid) for col in edges.T))
    return dict(sensitivity=trials, field_controls=field, common_gate_calibration=gatecal)


def ridge(energy, profile, penalty):
    """Follow a curvature ridge independently for each band and field."""
    scale = np.maximum(profile.max(axis=0), np.finfo(float).eps)
    strength = np.clip(profile / scale, -1, 1)
    move = penalty * (energy[:, None] - energy[None, :]) ** 2
    trace = np.zeros(strength.shape, dtype=int)
    score = strength[:, 0]
    candidates = np.arange(len(energy))
    for j in range(1, strength.shape[1]):
        proposal = score[:, None] - move
        best = proposal.argmax(axis=0)
        score = proposal[best, candidates] + strength[:, j]
        trace[:, j] = best
    selected = np.empty(strength.shape[1], dtype=int)
    selected[-1] = score.argmax()
    for j in range(len(selected) - 1, 0, -1):
        selected[j-1] = trace[selected[j], j]
    return selected


def lobe(energy, values, index, limit=8):
    """Curvature peak plus cumulative-rise 25/50/75% over its positive component."""
    if values[index] <= 0:
        return np.full(5, np.nan)
    i, j = index, index
    while i and energy[index] - energy[i] < limit and values[i] > 0:
        i -= 1
    while j + 1 < len(energy) and energy[j] - energy[index] < limit and values[j] > 0:
        j += 1
    xx = energy[i:j+1]
    yy = np.maximum(values[i:j+1], 0)
    total = cumulative_trapezoid(yy, xx, initial=0)
    if len(xx) < 3 or total[-1] <= 0:
        return np.full(5, np.nan)
    quantiles = np.interp(total[-1] * np.array([.25, .50, .75]), total, xx)
    return np.r_[energy[index], quantiles, quantiles[-1] - quantiles[0]]


def raw_panel(bias, gate, values):
    gate_sel = (gate >= V0 + C * .5) & (gate <= V0 + C * 3.65)
    step = float(np.median(np.diff(bias)))
    n = (gate[gate_sel] - V0) / C
    counts = []
    rows = []
    for sigma in (.6, 1.2, 2.4, 3.6):
        curv = gaussian_filter1d(values[:, gate_sel], sigma / step, axis=0, order=2) / step ** 2
        for penalty in (.04, .16):
            branches = []
            for sign, (lo, hi) in zip((1, -1), ((28, 69), (47, 90)), strict=True):
                energy = sign * bias[::sign]
                score = curv[::sign]
                cut = (energy >= lo) & (energy <= hi)
                path = ridge(energy[cut], score[cut], penalty) + np.flatnonzero(cut)[0]
                band = np.array([lobe(energy, col, i) for i, col in zip(path, score.T, strict=True)])
                band[:, :4] *= sign
                branches.append(band)
            for k, label in enumerate(("peak", "inner25", "middle50", "outer75")):
                x = (n >= .85) & (n <= 3.35)
                counts.append(dict(sigma_mev=sigma, penalty=penalty, marker=label,
                                   width_plus=float(np.nanmedian(branches[0][x, 4])),
                                   width_minus=float(np.nanmedian(branches[1][x, 4])),
                                   width_plus_at3=float(interp(n, branches[0][:, 4], np.array(3.))),
                                   width_minus_at3=float(interp(n, branches[1][:, 4], np.array(3.))),
                                   plus_at3=float(interp(n, branches[0][:, k], np.array(3.))),
                                   minus_at3=float(interp(n, branches[1][:, k], np.array(3.))),
                                   **mismatch(n[x], *(b[x, k] for b in branches), holdout=True)))
            for x, p, m in zip(n, *branches, strict=True):
                rows.append([sigma, penalty, x, *p, *m])
    return counts, rows


def image_pixels(image, side):
    dx = 0 if side == "c" else 403
    palette = image[612:619, 270 + dx:380 + dx].astype(float).mean(axis=0)
    x, y = np.meshgrid(np.arange(67, 371, 3) + dx, np.arange(652, 1098, 3))
    rgb = image[y.ravel(), x.ravel()].astype(float)
    x, y = x.ravel() - dx, y.ravel()
    distance, hue = cKDTree(palette).query(rgb)
    keep = (distance <= 14) & ((x < 290) | (y > 714))
    x, y, hue = x[keep], y[keep], hue[keep]
    test = ((x // 29) + 2 * (y // 35)) % 5 <= 1
    return x - 217.5, y - 874., hue * 50 / (len(palette) - 1), test


def register(image, panel, values, table):
    """Test competing maps after training against a disjoint spatial pixel sample."""
    x, y, target, test = image_pixels(image, panel)
    train = np.flatnonzero(~test)[::2]
    check = np.flatnonzero(test)
    result = []

    def evaluate(data, pars, subset):
        i, dx, j, dy = pars
        model = map_coordinates(data, (i + dx * x[subset], j + dy * y[subset]), order=1, mode="nearest")
        return np.clip(model, 0, 50) - target[subset]

    def record(name, data, pars):
        diff = evaluate(data, pars, check)
        i, dx, j, dy = pars
        bias_step = 200 / (327 * dx)
        gate_step = -10 / (61 * dy)
        result.append(dict(panel=panel, table=table, variant=name, n_train=len(train), n_test=len(check),
                           i_center=float(i), i_per_pixel=float(dx), j_center=float(j), j_per_pixel=float(dy),
                           bias0=float(-i * bias_step), bias_step=float(bias_step),
                           gate0=float(-j * gate_step), gate_step=float(gate_step),
                           rmse=float(np.sqrt(np.mean(diff**2))), p95=float(np.quantile(abs(diff), .95)),
                           correlation=float(np.corrcoef(target[check], target[check] + diff)[0, 1])))

    nominal = np.array([100/.6, 200/(327*.6), 45/.15, 10/(61*.15)])
    record("nominal", values, nominal)
    for name, di, dj in (("bias_offset_+2mV", -2/.6, 0), ("bias_offset_-2mV", 2/.6, 0),
                         ("gate_offset_+1V", 0, 1/.15), ("gate_offset_-1V", 0, -1/.15),
                         ("gate_offset_+5V", 0, 5/.15), ("gate_offset_-5V", 0, -5/.15)):
        record(name, values, nominal + [di, 0, dj, 0])
    for name, factor_bias, factor_gate in (("bias_scale_+2pct", 1.02, 1), ("bias_scale_-2pct", .98, 1),
                                          ("gate_scale_+2pct", 1, 1.02), ("gate_scale_-2pct", 1, .98)):
        record(name, values, nominal * [1, factor_bias, 1, factor_gate])
    for label, data in (("axes", values), ("transposed", values.T)):
        n, m = data.shape
        for si, sj in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            x_step = (n-1) / 327
            y_step = (m-1) / 550
            start = np.array([(n-1)/2, si*x_step, (m-1)/2, sj*y_step])
            widths = np.array([n*.10, x_step*.29, m*.18, y_step*.30])
            seeds = [start + [0, 0, fraction*widths[2], 0] for fraction in (-.7, 0, .7)]
            if label == "axes":
                oriented = nominal.copy()
                if si < 0:
                    oriented[:2] = [n-1-nominal[0], -nominal[1]]
                if sj < 0:
                    oriented[2:] = [m-1-nominal[2], -nominal[3]]
                seeds.append(oriented)
            fits = []
            for first in seeds:
                outcome = least_squares(lambda q: evaluate(data, q, train), first,
                                        bounds=(start-widths, start+widths), loss="soft_l1",
                                        f_scale=1., max_nfev=55, diff_step=1e-5)
                fits.append(outcome)
            best = min(fits, key=lambda fit: fit.cost)
            record(f"{label}_{si:+d}{sj:+d}", data, best.x)
    return result


def clean_json(obj):
    if isinstance(obj, dict):
        return {key: clean_json(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [clean_json(value) for value in obj]
    if isinstance(obj, (float, np.floating)) and not np.isfinite(obj):
        return None
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    root = args.root
    raw = root / "primary/stm"
    hashes = {}

    def read(path):
        content = path.read_bytes()
        hashes[str(path)] = sha256(content).hexdigest()
        return content

    read(raw / "wong.pdf")
    if hashes[str(raw / "wong.pdf")] != PAPER:
        raise ValueError("The published raster geometry is only calibrated to the pinned PDF")
    metadata = json.loads(read(raw / "3653524.json"))
    checks = {f["key"]: f["checksum"] for f in metadata["files"]}

    def author(key):
        content = read(raw / key)
        if "md5:" + md5(content, usedforsecurity=False).hexdigest() != checks[key]:
            raise ValueError(f"Unexpected Zenodo checksum for {key}")
        return np.loadtxt(content.splitlines())

    images = {}
    for page, shape in ((26, (612, 1200, 3)), (31, (1196, 800, 3))):
        p = root / f"w_raw{page}.png"
        read(p)
        with Image.open(p) as picture:
            images[page] = np.asarray(picture.convert("RGB"))
        if images[page].shape != shape:
            raise ValueError(f"Unexpected shape of {p}")
    read(root / "wong_raster/fig3.csv")
    summary = {"fwhm_mev": resolution(), "published": published(root, images)}
    ed5 = {key: author(key) for key in ED_KEYS}
    summary["ed5"] = [detail for panel in ("c", "d") for key, table in ed5.items()
                      for detail in register(images[31], panel, table, key)]
    summary["raw"] = {}
    headers = ["sigma_mev", "penalty", "nu"] + [
        f"{label}_{mark}" for label in ("plus", "minus")
        for mark in ("peak", "inner25", "middle50", "outer75", "width")]
    for panel in ("a", "b"):
        bias, gate, data = [author(f"fig_3{panel}_{field}") for field in ("bias", "gate", "didv")]
        summary["raw"][panel], tracks = raw_panel(1000*bias, gate[::-1], data[:, ::-1])
        with (args.output / f"raw_3{panel}.csv").open("x") as dest:
            writer = csv.writer(dest)
            writer.writerow(headers)
            writer.writerows(tracks)
    summary["inputs_sha256"] = hashes
    with (args.output / "summary.json").open("x") as dest:
        json.dump(clean_json(summary), dest, indent=2, allow_nan=False)
        dest.write("\n")


if __name__ == "__main__":
    main()
