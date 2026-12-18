"""Extract line shapes from Wong Fig. 3c,d and match independent AA arrays to the published axes."""
import argparse
import csv
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv
from science_ipt_wong_ab import original

PAPER = "a85f8e65cf24b0514a0441634e178dcda5b453f454ed98d97da016ec758c7994"
COLORS = {"plus": (241, 106, 121), "minus": (73, 192, 177)}


def read_figure(root, page, shape, inputs):
    pdf = root/"primary/stm/wong.pdf"
    if digest(pdf) != PAPER:
        raise ValueError("A different version of the paper needs a new calibration")
    path = root/f"w_raw{page}.png"
    data = np.asarray(Image.open(BytesIO(path.read_bytes())).convert("RGB"))
    inputs[str(path)] = digest(path)
    inputs[str(pdf)] = PAPER
    if data.shape[:2] != shape:
        raise ValueError("Different raster size")
    return data


def track(image, color, x, panel):
    mask = np.all(image[:, x] == color, axis=1)
    # Upper trace at each x is the 0 T trace. Exclude the legend separately.
    low = 106 if x < 950 else 85 if x < 969 else 39
    if panel == "d":
        low = 251 if x < 950 else 216
    hi = 209 if panel == "c" else 389
    indices = np.flatnonzero(mask[low:hi])+low
    if not len(indices):
        return np.nan, 0
    first = indices[:np.nonzero(np.diff(indices) > 1)[0][0]+1] if np.any(np.diff(indices) > 1) else indices
    return float(first.mean()), len(first)


def fig3(image):
    # Fit physical axes to the visible tick centers. Coordinates are pixel indices.
    gx, ox = np.polyfit(np.arange(-30, 41, 10), [891, 932, 973, 1014.5, 1055.5, 1095.5, 1136.5, 1178], 1)
    cy, oy = np.polyfit(np.arange(0, 41, 10), [207.5, 173.5, 139.5, 105.5, 71.5], 1)
    dy, od = np.polyfit(np.arange(0, 101, 20), [386.5, 353.5, 319.5, 286.5, 253.5, 220.5], 1)
    out = []
    for x in range(851, 1175):
        gate = (x-ox)/gx
        nu = (gate+1.1)/9.79
        if abs(nu) > 3.8 or abs(nu) < .08:
            continue
        r = dict(x=x, gate=gate, nu=nu)
        for key, color in COLORS.items():
            c, nc = track(image, color, x, "c")
            d, nd = track(image, color, x, "d")
            r.update({key: (c-oy)/cy, "mu_"+key: (d-od)/dy, "n_"+key: nc, "m_"+key: nd})
        out.append(r)
    check = []
    for sign in (-1, 1):
        cut = [r for r in out if .15 <= sign*r["nu"] <= 3.6]
        for key in COLORS:
            v = np.array([[r["nu"], r[key], r["mu_"+key]] for r in cut])
            good = np.all(np.isfinite(v), axis=1)
            a, b, c = v[good].T
            delta = c-b-15*a
            check.append(dict(sign=sign, channel=key, count=len(a), missing=len(v)-len(a),
                              scale=float(np.polyfit(a, c-b, 1)[0]), offset=float(delta.mean()),
                              rms=float(delta.std()), outlier=float(abs(delta-delta.mean()).max())))
    return out, check, [gx, ox, cy, oy, dy, od]


def align(image, values, key):
    """Fit location in the source table of each position on the *printed* axes.

    Use colormap inversion followed by bounded robust image registration.
    The mapping is tested on withheld horizontal and vertical strips.
    """
    offset = 0 if key == "c" else 403
    palette = image[612:619, 270+offset:380+offset].astype(float).mean(0)
    y, x = np.indices(image.shape[:2])
    # Remove legends, color scales, borders, ticks, and occupied caption boxes.
    keep = ((y >= 634) & (y <= 1146) & (x >= 65+offset) & (x <= 371+offset)
            & ((x < 298+offset) | (y > 702)))
    loc = np.flatnonzero(keep)
    yy, xx = y.ravel()[loc], x.ravel()[loc]
    rgb = image[yy, xx]
    distance, idx = cKDTree(palette).query(rgb)
    measured = 50*idx/(len(palette)-1)
    w = (xx-217.5-offset)*(200/326.)
    gate = (874-yy)*(80/488.)
    clean = distance < 19
    test = ((yy//43) % 4 == 2) | ((xx//32) % 5 == 2)
    learn = np.flatnonzero(clean & ~test)[::5]
    assess = np.flatnonzero(clean & test)

    def compare(q, indices):
        i0, step_i, j0, step_j = q
        a = i0+step_i*w[indices]
        b = j0+step_j*gate[indices]
        estimate = map_coordinates(values, [a, b], order=1, mode="nearest")
        return np.clip(estimate, 0., 50.)-measured[indices]

    def trial(si, sj):
        # An affine mapping in each axis. Both signs include the alternate orientation.
        n, m = values.shape
        start = np.array([.5*(n-1), si*1.665, .5*(m-1), sj*6.667])
        gap = np.array([10., .12, 62., 1.5])
        options = []
        for shift in (-45., -22., 0., 22., 45.):
            z = start+[0., 0., shift, 0.]
            result = least_squares(compare, z, bounds=(start-gap, start+gap), args=(learn,),
                                   loss="soft_l1", f_scale=1., max_nfev=90, diff_step=1.e-5)
            options.append(result)
        best = min(options, key=lambda s: s.cost)
        d = compare(best.x, assess)
        actual = measured[assess]
        return dict(key=key, si=si, sj=sj, learn=len(learn), assess=len(assess), cost=best.cost/len(learn),
                    i0=best.x[0], step_i=best.x[1], j0=best.x[2], step_j=best.x[3],
                    dw=1/best.x[1], w0=-best.x[0]/best.x[1], dg=1/best.x[3], g0=-best.x[2]/best.x[3],
                    rmse=float(np.sqrt(np.mean(d*d))), mae=float(np.mean(abs(d))),
                    p95=float(np.quantile(abs(d), .95)), correlation=float(np.corrcoef(actual+d, actual)[0, 1]))
    return [trial(si, sj) for si in (1, -1) for sj in (-1, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    a = parser.parse_args()
    prepare(a.out, paper=PAPER, panels=["3c", "3d", "ED5c", "ED5d"], seed=None)
    files = {}
    im = read_figure(a.root, 26, (612, 1200), files)
    data, checks, axes = fig3(im)
    write_csv(a.out/"fig3.csv", data)
    write_csv(a.out/"checks.csv", checks)
    json_dump(a.out/"tick_fit.json", axes)
    print(checks, flush=True)
    im = read_figure(a.root, 31, (1196, 800), files)
    matches = []
    for k in ("c", "d"):
        path = a.root/f"primary/stm/ext_fig_5{k}"
        table = original(path, path.name, False)
        files[str(path)] = digest(path)
        answers = align(im, table, k)
        print(min(answers, key=lambda r: r["cost"]), flush=True)
        matches.extend(answers)
    write_csv(a.out/"match.csv", matches)
    json_dump(a.out/"inputs.json", files)


if __name__ == "__main__":
    main()
