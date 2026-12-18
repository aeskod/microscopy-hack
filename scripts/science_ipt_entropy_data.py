"""Independent temperature traces of Zhang, Saito and Rozen from published tables."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from cascade_science.entropy_contrast import Curve, ExactLine, oriented, steps
from science_ipt_runs import KB, digest, prepare
from science_ipt_weights import write_csv
from science_ipt_zhang import DENSITY, HASH, checked

ROOT = Path("outputs/primary")
ROZEN = "https://raw.githubusercontent.com/uzondi/MA_Pomeranchuk/352b3e82e83d1595e463ef867a271ea26851fe3d/"
SAITO = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-021-03409-2/MediaObjects/"
FILES = {
    "rozen/DataPerFigure.mat": (ROZEN+"DataPerFigure.mat",
                                "bd03741c1726acf3da0f3d0a90ab14764f71f11c30cbb75b51d416a4a5065795"),
    "rozen/RawDataStruct.mat": (ROZEN+"RawDataStruct.mat",
                                "6ce7f4fca7b74f3ec9e5ec07f73df4598f85facd637f5ac1b9638eca201103f3"),
    "saito/Fig3.csv": (SAITO+"41586_2021_3409_MOESM5_ESM.csv",
                      "886b2a1c2f58fac8639cd9d242d89d44ab6864969f52e0b4e71129d2bfd26f18"),
    "saito/Fig4.csv": (SAITO+"41586_2021_3409_MOESM6_ESM.csv",
                      "fa0c20ee6d1d7b8b42bff50218363f2a254627105c81f94a1a3f6d0de2d3b726"),
}
PRIMARY = ("zhang_b", "zhang_c", "saito", "rozen")
WINDOWS = {
    "zhang_b": [(11.46, 40.8), (7.15, 12.76), (12.76, 20.19), (10.16, 20.19),
                (20.19, 31.96), (31.96, 40.8), (20.19, 40.8), (40.8, 60.)],
    "saito": [(12., 40.), (8., 12.), (12., 20.), (20., 32.), (32., 40.),
              (20., 40.), (40., 59.), (59., 96.)],
    "rozen": [(4.505, 15.22485), (2.8, 4.505), (4.505, 8.794), (8.794, 15.22485)],
}
WINDOWS["zhang_c"] = WINDOWS["zhang_b"][:-1]


def verified(root, key):
    p = root/key
    if digest(p) != FILES[key][1]:
        raise ValueError(f"Source changed: {p}")
    return p


def rozen(root):
    """Temperatures from matching the seven 0 T potential arrays to the raw data."""
    fig = loadmat(verified(root, "rozen/DataPerFigure.mat"), simplify_cells=True,
                  variable_names=("f2c", "f2e", "f3b"))
    raw = loadmat(verified(root, "rozen/RawDataStruct.mat"), simplify_cells=True,
                  variable_names=("All_Curves_simple",))["All_Curves_simple"]["B_0"]
    x, y = fig["f2c"]["x"], fig["f2c"]["y"]
    if len(raw) != 7 or x.shape != y.shape or x.shape != (7, 799):
        raise ValueError("Unexpected Rozen local data")
    rows, curves = [], []
    for r in raw:
        # The raw potentials are in V, the plotted energies in meV.
        error = np.max(abs(y-1000*r["Mu"]), axis=1)
        i, = np.flatnonzero(error < 1.e-11)
        if not np.array_equal(x[i], r["Nu"]) or r["B"] != 0:
            raise ValueError("Incompatible field or filling")
        curves.append(Curve(r["T"], x[i], y[i]))
        rows.append(dict(row=i, scan=r["ScanNumber"], T=r["T"], B=r["B"],
                         angle_field=r["Angle"], max_error=error[i]))
    if sorted(r["row"] for r in rows) != list(range(7)):
        raise ValueError("Ambiguous correspondence")
    return curves, rows, fig


def saito(root):
    p = verified(root, "saito/Fig4.csv")
    with p.open(encoding="utf-8-sig") as f:
        h = next(csv.reader(f))
    labels = [float(s.removesuffix("K")) for s in h[::3]]
    if labels != [1.7, 2, 8, 12, 16, 20, 26, 32, 40, 59, 76, 96] or h[1::3] != ["v"]*12:
        raise ValueError("Unexpected Saito temperature labels")
    table = np.genfromtxt(p, delimiter=",", skip_header=1)
    if table.shape != (791, 36):
        raise ValueError("Unexpected Saito table")
    curves = []
    for i, t in enumerate(labels):
        x, y = table[:, 3*i+1:3*i+3].T
        ok = np.isfinite(x+y)
        if not np.all(ok[:ok.sum()]) or np.max(abs(np.diff(x[ok])-.01)) > 1.e-6:
            raise ValueError("Internal gap in Saito trace")
        if t >= 8:
            curves.append(Curve(t, x[ok], y[ok], derivative=True))
    # Fig 3c entropy, zero parallel field. The nominal zero has a small digitized offset.
    with verified(root, "saito/Fig3.csv").open() as f:
        rec = csv.reader(f, delimiter="\t")
        if next(rec)[20:23] != ["Fig3c", "nu", "s_0T"]:
            raise ValueError("Missing zero field entropy")
        s = np.array([[float(r[21]), float(r[22])] for r in rec if r[21]])
    return curves, s.T


def series(root=ROOT):
    n, t, d, x, labels, mu = checked(root/"zhang/supplementaryFiles_")
    s, _ = saito(root)
    r, _, _ = rozen(root)
    return {"zhang_b": [Curve(k, n, y*DENSITY, True) for k, y in zip(t, d, strict=True)],
            "zhang_c": [Curve(k, x, y) for k, y in zip(labels, mu, strict=True)],
            "saito": s, "rozen": r}


def windows(data):
    pairs = {}
    for name in PRIMARY:
        for i, match in enumerate(WINDOWS[name]):
            pair = [min(data[name], key=lambda c: abs(c.t-k)) for k in match]
            if pair[0].t >= pair[1].t or max(abs(p.t-k) for p, k in zip(pair, match, strict=True)) > .5:
                raise ValueError("Missing temperature")
            pairs[name if not i else f"{name}_{i}"] = pair
    return pairs


def sides(name):
    # The lower edge of Zhang 2b contains a spike. Use only the positive intervals.
    return (1,) if name.startswith("zhang") else (1, -1)


def reported_entropy(root):
    _, rows, fig = rozen(root)
    _, (u, s) = saito(root)
    # Fig. 3b and Fig. 2e row assignments from the figures, unlike the raw trace match above.
    items = [("saito_3c", "4.2...12", u, s), ("rozen_2e", "about 10", fig["f2e"]["x"][3], fig["f2e"]["y"][3])]
    for i, temp in enumerate(("40...70", "20...32", "4...16")):
        items.append(("rozen_3b", temp, fig["f3b"]["x"][i], fig["f3b"]["y"][i]))
    result = []
    for label, temp, x, y in items:
        if min(np.diff(x)) <= 0:
            raise ValueError("Unordered entropy")
        for v in np.arange(-40, 41)/10:
            if x[0] <= v <= x[-1]:
                val = np.interp(v, x, y)
                result.append(dict(label=label, temperature=temp, nu=v, s=val,
                                   relative=val-np.interp(0, x, y)))
    return rows, result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args()
    data = series(a.root)
    rows, reported = reported_entropy(a.root)
    pairs = windows(data)
    prepare(a.out, source=FILES, zhang_xlsx=HASH, root=str(a.root),
            temperatures={k: (x.t, y.t) for k, (x, y) in pairs.items()}, seed=None)
    write_csv(a.out/"local.csv", rows)
    write_csv(a.out/"reported.csv", reported)
    table, summary = [], []
    line = lru_cache(maxsize=None)(ExactLine)
    for name, (lo, hi) in pairs.items():
        for sign in sides(name):
            count = min(4, int(min(sign*q.x[-1 if sign > 0 else 0] for q in (lo, hi))))
            vs = np.arange(10*count+1)/10
            vals = oriented(lo, hi, vs, sign)
            entropy = -oriented(lo, hi, vs, sign, True)/(KB*(hi.t-lo.t))
            exact = steps(line(lo), line(hi), count, sign)
            check = np.r_[0., np.cumsum([float(d) for d in exact])]
            if max(abs(entropy[::10]-check)) > 5.e-10:
                raise ArithmeticError("Independent primitives disagree")
            meta = dict(name=name, sign=sign, low=lo.t, high=hi.t)
            for x, dy, dx in zip(vs, vals, entropy, strict=True):
                table.append(dict(**meta, nu=x*sign, du=dy, relative=dx))
            col = {f"d{j}": float(exact[j]) if j < count else None for j in range(4)}
            summary.append(dict(**meta, du03=vals[3], du07=vals[7],
                                a0=check[3]-3*check[2]+3*check[1], **col))
            if name in PRIMARY:
                print(name, sign, lo.t, hi.t, np.round([vals[3], vals[7], *map(float, exact)], 6))
    write_csv(a.out/"curves.csv", table)
    write_csv(a.out/"intervals.csv", summary)


if __name__ == "__main__":
    main()
