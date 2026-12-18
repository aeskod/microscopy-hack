"""Compare recurrent shape changes in original Wong AA maps against spectral translation."""

import argparse
from dataclasses import dataclass
from hashlib import md5, sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import differential_evolution
from scipy.stats import rankdata


@dataclass(frozen=True)
class Raster:
    page: int
    box: tuple[int, int, int, int]
    palette: tuple[int, int, int]
    bias: tuple[float, float]
    gate: tuple[float, float]
    vmax: float


# Coordinates of the raw-conductance panels and horizontal color scales in the
# embedded arXiv v2 bitmap. Axes are increasing after bottom-to-top raster inversion.
RASTERS = {
    "2a": Raster(28, (49, 26, 217, 350), (140, 216, 19), (-60, 60), (-50, 40), 9.4),
    "2b": Raster(28, (508, 26, 676, 350), (599, 675, 19), (-40, 40), (-40, 30), 83.),
    "2c": Raster(28, (49, 419, 217, 742), (140, 216, 411), (-60, 60), (-40, 44), 82.),
    "2d": Raster(28, (508, 419, 676, 742), (599, 675, 411), (-40, 40), (-44, 44), 200.),
}
EXPLICIT_RASTERS = {
    "1low": Raster(24, (329, 48, 587, 571), (438, 561, 34), (-75, 75), (-50, 50), 30.),
    "4a": Raster(30, (43, 34, 286, 518), (139, 253, 21), (-40, 40), (-45, 45), 7.),
    "4b": Raster(30, (43, 617, 288, 1103), (144, 259, 606), (-60, 60), (-53, 50), 90.),
}


def checked(folder, key, inventory, provenance):
    path = folder / key
    raw = path.read_bytes()
    entry = inventory[key]
    if len(raw) != entry["size"] or "md5:" + md5(raw, usedforsecurity=False).hexdigest() != entry["checksum"]:
        raise ValueError(f"Zenodo checksum mismatch: {key}")
    provenance[key] = {"md5": entry["checksum"], "sha256": sha256(raw).hexdigest(), "size": len(raw)}
    return np.loadtxt(path)


def describe_axis(axis):
    return dict(
        endpoints=axis[[0, -1]].tolist(), points=len(axis),
        step=np.quantile(np.abs(np.diff(axis)), [0, .5, 1]).tolist(),
    )


def with_axes(folder, prefixes, inventory, provenance):
    w, g, z, current = [checked(folder, prefixes.format(field), inventory, provenance)
                        for field in ("bias", "gate", "didv", "current")]
    if w.ndim != 1 or g.ndim != 1 or z.shape != (len(w), len(g)) or current.shape != z.shape:
        raise ValueError(f"Arrays do not match the supplied axes: {prefixes}")
    w = w * 1000
    raw_axes = dict(bias=describe_axis(w), gate=describe_axis(g))
    complete = np.isfinite(z).all(axis=0)
    if (not np.array_equal(np.isfinite(z), np.isfinite(current))
            or np.isfinite(z[:, ~complete]).any()):
        raise ValueError(f"Partially measured spectra: {prefixes}")
    raw_axes["excluded_gate_values"] = g[~complete].tolist()
    g, z = g[complete], z[:, complete]
    ix, iy = np.argsort(w), np.argsort(g)
    if not (np.diff(w[ix]) > 0).all() or not (np.diff(g[iy]) > 0).all():
        raise ValueError(f"Duplicate coordinates: {prefixes}")
    return w[ix], g[iy], z[np.ix_(ix, iy)], raw_axes


def raster_colors(image, raster):
    left, top, right, bottom = raster.box
    start, end, line = raster.palette
    palette = image[line, start:end + 1, :3].astype(float)
    i, j = np.meshgrid(np.linspace(.04, .96, 43), np.linspace(.04, .96, 61))
    test = np.indices(i.shape).sum(axis=0) % 2 == 0
    visible = (i < .55) | (j < .83)  # Published label at upper right.
    i, j, test = i[visible], j[visible], test[visible]
    x = np.rint(left + i * (right - left)).astype(int)
    y = np.rint(bottom - j * (bottom - top)).astype(int)
    rgb = image[y, x, :3].astype(float)
    distance = ((rgb[:, None] - palette) ** 2).sum(axis=2)
    nearest = distance.argmin(axis=1)
    good = distance[np.arange(len(nearest)), nearest] < 40**2
    return i[good], j[good], nearest[good] / (len(palette) - 1), test[good]


def corr(left, right):
    left, right = left - left.mean(), right - right.mean()
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    return float((left @ right) / denom) if denom else 0.


def register(z, image, raster):
    """Qualify a raster orientation on held-out pixels after fitting small edge shifts."""
    x, y, color, test = raster_colors(image, raster)
    initial = np.array([0., 1., 0., 1.])

    def quality(a, xy, mask):
        x0, x1, y0, y1 = a
        u = (x0 + x * (x1 - x0)) * (xy.shape[0] - 1)
        v = (y0 + y * (y1 - y0)) * (xy.shape[1] - 1)
        pred = map_coordinates(xy, np.array([u[mask], v[mask]]), order=1, mode="nearest")
        good = np.isfinite(pred)
        return corr(np.clip(pred[good] / raster.vmax, 0, 1), color[mask][good]) * good.mean()

    trials = []
    for transpose, reverse_x, reverse_y in product((False, True), repeat=3):
        xy = z.T if transpose else z
        xy = xy[::(-1 if reverse_x else 1), ::(-1 if reverse_y else 1)]
        fixed = quality(initial, xy, ~test)
        trial = differential_evolution(lambda a: -quality(a, xy, ~test),
                                       bounds=[(-.08, .40), (.60, 1.08)] * 2,
                                       x0=initial, popsize=7, maxiter=45, seed=0, tol=.0005)
        trials.append((float(-trial.fun), transpose, reverse_x, reverse_y, trial.x,
                       fixed, quality(trial.x, xy, test), xy))
    trials.sort(key=lambda t: t[0], reverse=True)
    best, second = trials[:2]
    score, transpose, reverse_x, reverse_y, a, fixed, validation, xy = best
    result = dict(transpose=transpose, reverse_bias=reverse_x, reverse_gate=reverse_y,
                  fitted_raw_indices=a.tolist(), train=score, held_out=validation,
                  fixed_train=fixed, next_orientation=second[0], points=len(color))
    if validation < .85 or score - second[0] < .02:
        return xy, None, None, result
    w = raster.bias[0] + (np.linspace(0, 1, xy.shape[0]) - a[0]) * np.ptp(raster.bias) / (a[1] - a[0])
    g = raster.gate[0] + (np.linspace(0, 1, xy.shape[1]) - a[2]) * np.ptp(raster.gate) / (a[3] - a[2])
    return xy, w, g, result


def explicit_raster_correlation(w, g, z, image, raster):
    x, y, color, _ = raster_colors(image, raster)
    u = np.interp(raster.bias[0] + x * np.ptp(raster.bias), w, np.arange(len(w)))
    v = np.interp(raster.gate[0] + y * np.ptp(raster.gate), g, np.arange(len(g)))
    return {f"flip_{fx}_{fy}": corr(np.clip(map_coordinates(data, [u, v], order=1)
                                             / raster.vmax, 0, 1), color)
            for fx, fy in product((False, True), repeat=2)
            for data in (z[::(-1 if fx else 1), ::(-1 if fy else 1)],)}


def load_rasters(pdf_path, rasters_dir, extracted):
    from PIL import Image
    from io import BytesIO

    pages = {r.page for r in (RASTERS | EXPLICIT_RASTERS).values()}
    if extracted is not None:
        return {page: np.array(Image.open(extracted / f"page{page}_img0.png").convert("RGB"))
                for page in pages}

    import pymupdf

    result = {}
    with pymupdf.open(pdf_path) as pdf:
        for page in pages:
            figures = pdf[page].get_images()
            if len(figures) != 1:
                raise ValueError(f"Unexpected raster count on PDF page {page}")
            embed = pdf.extract_image(figures[0][0])
            result[page] = np.array(Image.open(BytesIO(embed["image"])).convert("RGB"))
            (rasters_dir / f"source_figure_{page}.png").write_bytes(embed["image"])
    return result


def norm(spectra, kind):
    if kind == "rank":
        spectra = rankdata(spectra, axis=0)
    spectra = spectra - spectra.mean(axis=0)
    scale = np.linalg.norm(spectra, axis=0)
    return np.divide(spectra, scale, out=np.zeros_like(spectra), where=scale > 0)


def resample(w, g, z, blur, gate_coord):
    energy = np.arange(-30., 30.25, .25)
    if w[0] > energy[0] or w[-1] < energy[-1]:
        raise ValueError("Missing measured energies inside the comparison window")
    z = np.column_stack([np.interp(energy, w, col) for col in z.T])
    if blur:
        z = gaussian_filter1d(z, blur / 2.355 / .25, axis=0, mode="nearest")
    if gate_coord != "index":
        g = (g - g[0]) / (g[-1] - g[0])
        if gate_coord == "warp+":
            g = g + .4 * g * (1 - g)
        if gate_coord == "warp-":
            g = g - .4 * g * (1 - g)
    else:
        g = np.linspace(0, 1, len(g))
    return energy, g, z


def distances(energy, g, z, norm_kind, gap, lag, allowed_shift=4.):
    """Symmetric ±half translations, hard separation from the Fermi dip."""
    n = len(g)
    baseline_centers = np.linspace(0, 1, 101)
    target = np.arange(-25., 25.01, .5)
    if gap:
        target = target[np.abs(target) >= gap + allowed_shift / 2]
    left = np.searchsorted(g, baseline_centers - lag / 2)
    right = np.searchsorted(g, baseline_centers + lag / 2)
    left, right = np.clip(left, 1, n - 1), np.clip(right, 1, n - 1)

    def closest(index, values):
        idx = np.where(abs(g[index] - values) < abs(g[index - 1] - values), index, index - 1)
        return idx[np.newaxis, :]

    left = closest(left, baseline_centers - lag / 2)
    right = closest(right, baseline_centers + lag / 2)
    same = left.ravel() == right.ravel()
    allowed = np.arange(-allowed_shift, allowed_shift + .1, .5)
    scores = []
    for displacement in allowed:
        i = np.searchsorted(energy, target - displacement / 2)[:, np.newaxis]
        j = np.searchsorted(energy, target + displacement / 2)[:, np.newaxis]
        a, b = norm(z[i, left], norm_kind), norm(z[j, right], norm_kind)
        scores.append(np.linalg.norm(a - b, axis=0) / np.sqrt(2))
    score = np.min(scores, axis=0)
    score[same] = np.nan
    return score


AREAS = {"all": (.12, .88), "lower": (.12, .46), "upper": (.54, .88)}


def recurrent_resets(drift, lag, region):
    lower, upper = AREAS[region]
    positions = np.linspace(0, 1, len(drift))
    offset = int(round(max(.06, 2 * lag) * (len(drift) - 1)))
    ii = np.arange(offset, len(drift) - offset)
    excess = np.full_like(drift, np.nan)
    excess[ii] = drift[ii] - (drift[ii - offset] + drift[ii + offset]) / 2
    subset = np.flatnonzero((positions >= lower) & (positions <= upper) & np.isfinite(excess))
    chosen = []
    for i in subset[np.argsort(-excess[subset], kind="stable")]:
        if all(abs(positions[i] - prior[0]) >= .079999 for prior in chosen):
            chosen.append((float(positions[i]), float(excess[i]), float(drift[i])))
        if len(chosen) == 3:
            return dict(score=max(0., chosen[-1][1]), events=chosen)
    return dict(score=None, events=chosen)


def measures(w, g, z, gate_coordinates):
    for blur, gate_coord in product((0., 3.), gate_coordinates):
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite map values")
        e, s, zz = resample(w, g, z, blur, gate_coord)
        for kind, gap, lag in product(("linear", "rank"), (0., 3.), (.02, .04)):
            curve = distances(e, s, zz, kind, gap, lag)
            for region in AREAS:
                reset = recurrent_resets(curve, lag, region)
                yield dict(blur=blur, gate=gate_coord, norm=kind, gap=gap, lag=lag,
                           region=region, gate_range=g[[0, -1]].tolist(),
                           event_gate_v=np.interp([item[0] for item in reset["events"]], s, g).tolist(),
                           **reset)


def panel_measures(w, g, z, plotted, has_original_axes):
    domains = {"plotted": plotted, "native": (g[0], g[-1]),
               "low_common": (-38., 2.), "central": (-32., 32.)}
    result = {}
    full_panel_plotted = plotted[0] <= g[0] and g[-1] <= plotted[1]
    for domain, (left, right) in domains.items():
        if left < g[0] - 2 or right > g[-1] + 2:
            continue
        mask = (g >= left) & (g <= right)
        if domain == "native" and full_panel_plotted and "plotted" in result:
            continue
        coords = ("index", "voltage", "warp+", "warp-") if domain == "plotted" else ("index", "voltage")
        bias_maps = [(0., 1.)]
        if not has_original_axes and domain == "plotted":
            bias_maps = product((0., -2., 2.), (1., .95, 1.05))
        result[domain] = {
            f"{shift:g},{scale:g}": list(measures(w * scale + shift, g[mask], z[:, mask], coords))
            for shift, scale in bias_maps
        }
    return result


def summarize(results):
    def config(row):
        return tuple(row[name] for name in ("blur", "gate", "norm", "gap", "lag", "region"))

    comparison = {}
    for key, domains in results.items():
        if key in ("4a", "4b"):
            continue
        comparison[key] = {}
        for domain, variants in domains.items():
            for control in ("4a", "4b"):
                other = results[control]
                if domain not in other and domain != "native":
                    continue
                reference = {config(row): row["score"] for row in other.get(domain, other["plotted"])["0,1"]}
                counts = {region: dict(higher=0, lower=0, tie=0, unavailable=0) for region in AREAS}
                for values in variants.values():
                    for row in values:
                        pair = row["score"], reference.get(config(row))
                        if None in pair:
                            relation = "unavailable"
                        elif abs(pair[0] - pair[1]) < 1.e-12:
                            relation = "tie"
                        else:
                            relation = "higher" if pair[0] > pair[1] else "lower"
                        counts[row["region"]][relation] += 1
                comparison[key].setdefault(domain, {})[control] = counts
    return comparison


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--register-only", action="store_true")
    p.add_argument("--extracted", type=Path, help="Read already extracted PDF bitmaps")
    a = p.parse_args()
    a.output.mkdir(exist_ok=True)
    meta = json.loads((a.data / "3653524.json").read_text())
    inventory = {f["key"]: f for f in meta["files"]}
    provenance, registration, results = {}, {}, {}
    images = load_rasters(a.data / "wong.pdf", a.output, a.extracted)
    for key, raster in RASTERS.items():
        raw = checked(a.data, f"ext_fig_{key}", inventory, provenance)
        z, w, g, proof = register(raw, images[raster.page], raster)
        registration[key] = proof
        if w is None:
            print(key, "unregistered", proof, flush=True)
            continue
        proof.update(bias=describe_axis(w), gate=describe_axis(g))
        complete = np.isfinite(z).all(axis=0)
        proof["incomplete_columns"] = np.flatnonzero(~complete).tolist()
        if not complete.all():
            # Published files end in a single partially acquired spectrum.
            if not np.array_equal(np.flatnonzero(~complete), [0]) and not np.array_equal(
                    np.flatnonzero(~complete), [len(complete) - 1]):
                raise ValueError(f"Non-terminal spectrum missing in panel {key}")
            g, z = g[complete], z[:, complete]
        print(key, proof, flush=True)
        if not a.register_only:
            results[key] = panel_measures(w, g, z, raster.gate, has_original_axes=False)

    for key, prefix in (("1low", "fig_1_{}_low_res"), ("1high", "fig_1_{}_high_res"),
                        ("4a", "ext_fig_4a_{}"), ("4b", "ext_fig_4b_{}")):
        if a.register_only and not (a.data / prefix.format("didv")).exists():
            continue
        w, g, z, axes = with_axes(a.data, prefix, inventory, provenance)
        if key in EXPLICIT_RASTERS:
            scale = EXPLICIT_RASTERS[key]
            axes["raster_correlations"] = explicit_raster_correlation(w, g, z, images[scale.page], scale)
        registration[key] = axes
        print(key, axes, flush=True)
        if not a.register_only:
            gate_display = EXPLICIT_RASTERS[key].gate if key in EXPLICIT_RASTERS else (g[0], g[-1])
            results[key] = panel_measures(w, g, z, gate_display, has_original_axes=True)
    payload = dict(zenodo_record=meta["id"], pdf_sha256=sha256((a.data / "wong.pdf").read_bytes()).hexdigest(),
                   script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   provenance=provenance, registration=registration, results=results,
                   comparison=summarize(results) if not a.register_only else {})
    (a.output / "result.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
