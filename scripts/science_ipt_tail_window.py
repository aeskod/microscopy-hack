"""Test the scale of the tail obstruction without extrapolating the public finite spectrum."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from cascade_science.atomic_chain import Chain
from cascade_science.ipt_contour import Line
from cascade_science.ipt_reference import moment
from cascade_science.radial import Hexagon
from cascade_science.thf_reference import Lattice, Model
from science_ipt_centers import key, LAYOUT
from science_ipt_ctcheck import read
from science_ipt_runs import CONTROL, KB, data_path, digest, prepare
from science_ipt_weights import write_csv


RADII = [144., 180., 210., 225., 240., 300., 360., 480., 600., 768., 900., 1050., 1200.]
FAR = [1500., 1800., 2100., 2400., 3000., 3600., 4200., 4800.]
REL = .03
LINES = ["line_a", "line_c", "line_f", "line_g", "eta_f", "eta_g", "eta_l6", "eta_radial"]


@lru_cache(maxsize=256)
def variance(p, length):
    if length:
        return float(Lattice.build(p, length).variance)
    return float(Hexagon(p, 640).variance)


def amplitudes(name, p, row, length, source, level, eta):
    n, d, nu = float(row["nf"]), float(row["pair"]), float(row["nu"])
    c = float(moment(n, d, 1.))
    if (not 0 < n < 1 or not c > 0 or
            "moment" in row and abs(c*p.u**2-float(row["moment"])) > 1.e-5):
        raise ValueError("Invalid static data")
    h = variance(p, length)  # Γc = 1 meV
    a = Chain.build(1/(KB*11.6), p.u, float(row["mu"])).bath_mass if eta > 0 else 0.
    # Everything below is normalized by H = variance * Γc.
    values = dict(source=source, model=name, nu=nu, level=level, start=int(row.get("start", 0)),
                  trial=int(row.get("trial", -1)), length=length, n=n, pair=d, c=c, h=h, eta=eta,
                  ratio=c/(7*n*(1-n)), b2_eta_over_h=a*eta/h, ex_p=c+7*(1-n), ex_m=c+7*n,
                  ipt_p=c*(1+1/n+a*eta/h), ipt_m=c*(1+1/(1-n)+a*eta/h))
    if abs((values["ipt_p"]-values["ipt_m"])-values["ratio"]*(values["ex_p"]-values["ex_m"])) > 1.e-11:
        raise ArithmeticError("Inconsistent sign convention")
    return values


def kernel(z, extend=False):
    w = z.real
    radii = np.array([r for r in RADII+(FAR if extend else []) if r*(1+8*REL) <= w[-1]])
    if not len(radii) or w[-1] != -w[0] or not np.allclose(np.diff(w), w[1]-w[0]):
        raise ValueError("Unknown frequency grid")
    scale = np.array([radii, -radii])[:, :, None]
    x = (z/scale-1)/REL
    k = -(w[1]-w[0])/(np.sqrt(2*np.pi)*REL)*z**4*np.exp(-x*x/2)/abs(scale)
    k[:, :, [0, -1]] *= .5
    return radii, k


def collect(values, p, op, sigma):
    """-Im ∫ z^4 σ(z) Gaussian(z) dz divided by A Γc. Inputs contain S=U²σ."""
    radii, basis = op
    result = (basis@sigma).imag/(p.u**2*values["h"])
    if not np.isfinite(result).all():
        raise ArithmeticError("Invalid weighted tail")
    for r, (u, v) in zip(radii, result.T, strict=True):
        a, b = values["ipt_p"], values["ipt_m"]
        yield dict(**values, radius=r, plus=u, minus=v, max_err=max(abs(u/a-1), abs(v/b-1)),
                   gap=float(np.hypot(u-a, v-b)), goal_gap=float(np.hypot(u-values["ex_p"], v-values["ex_m"])))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--centers", type=Path, default=Path("outputs/centers"))
    ap.add_argument("--far", action="store_true", help="Include the 6144 meV independent integration")
    a = ap.parse_args()
    lines = LINES+(["line_far"] if a.far else [])
    inputs = {}

    def track(f):
        inputs[str(f)] = digest(f)
        return f

    def rows(f):
        return read(track(f))

    base, line = [], []
    ids = {key(r, int(r["level"])): r for r in rows(a.centers/"bindings.csv")}
    shared = {tag: rows(a.root/tag/"steps.csv") for tag in ["bridge", "continuum_retry"]}
    archive = rows(a.root/"inverse"/"inverse.csv")
    allowed = {r["model"] for r in archive}
    models = {}
    for name in sorted(allowed):
        path = track(data_path()/"theory/ipt"/(name+".npz"))
        with np.load(path, allow_pickle=False) as f:
            p = Model.from_params(json.loads(str(f["params_json"]))["thf"])
            models[name] = p
            w, nu, sigma, mu = f["w"].astype(float), f["nu"], f["sigma"].astype(complex), f["mu"]
        op = kernel(w)
        found = {float(r["nu"]): r for r in archive if r["model"] == name}
        if len(found) != len(nu):
            raise ValueError("Missing inverse row")
        for j, s in enumerate(sigma):
            r = found[round(float(nu[j]), 1)]
            if abs(float(r["mu"])-mu[j]) > 1.e-10:
                raise ValueError("Unpaired archive")
            state = amplitudes(name, p, r, 6, "inverse", -1, .25)
            base.append(state)
            line.extend(collect(state, p, op, s))
        for tag in ("nested", "bridge", "continuum", "continuum_retry"):
            records = shared[tag] if tag in shared else rows(a.root/tag/name/"steps.csv")
            for r in records:
                if r["model"] != name:
                    continue
                k = int(r["level"]) if "level" in r else {1024: 4, 2048: 5}[int(r["size"])]
                entry = ids.pop(key(r, k))
                if r["index"] != entry["index"] or tag != entry["source"]:
                    raise ValueError("Unpaired trajectory")
                base.append(amplitudes(name, p, r, LAYOUT[k][1], tag, k, 0.))
    if ids or len(base) != 21314+3444 or len(models) != 86:
        raise ArithmeticError("Changed population")
    for name in lines:
        folder = a.root/name
        cfg = json.loads(track(folder/"run.json").read_text())["settings"]
        if cfg["temperature"] != 11.6 or cfg["length"] not in (0, 6):
            raise ValueError("Unexpected temperature")
        grid = Line(**cfg["contour"])
        op = kernel(grid.z, name == "line_far")
        selected = []
        for r in rows(folder/"roots.csv"):
            eta = float(r.get("eta", 0.))
            if eta not in (0., .25):
                continue
            path = track(folder/r["file"])
            if inputs[str(path)] != r["sha256"] or r.get("passed", "True") != "True":
                raise ValueError("Incorrect contour root")
            with np.load(path, allow_pickle=False) as f:
                s = f["sigma"]
            p = models[CONTROL]
            state = amplitudes(CONTROL, p, r, cfg["length"], name, -2, eta)
            selected.append(state)
            line.extend(collect(state, p, op, s))
        if len(selected) != 41:
            raise ValueError("Incomplete contour series")
    prepare(a.out, inputs=inputs, radii=RADII+(FAR if a.far else []), relative=REL, support=8, temperature=11.6,
            normalization="H=A*Gamma_c", gamma=1., seed=None)
    write_csv(a.out/"static.csv", base)
    write_csv(a.out/"finite.csv", line)
    summary = []
    for i in sorted({r["level"] for r in base}):
        vals = [r for r in base if r["level"] == i]
        for tol in (0., 1.e-3):
            active = [r for r in vals if abs(r["n"]-.5) >= tol]
            v = np.array([r["ratio"] for r in active])
            a0, b, c, d, e = np.quantile(v, [0, .05, .50, .95, 1])
            summary.append(dict(level=i, tol=tol, count=len(v), min=a0, q05=b, median=c, q95=d, max=e,
                                invalid=int(sum((v <= 0) | (v >= 1)))))
    write_csv(a.out/"ratios.csv", summary)
    stats = []
    for source in ["inverse", *lines]:
        sample = [r for r in line if r["source"] == source]
        for radius in sorted({r["radius"] for r in sample}):
            group = [r for r in sample if r["radius"] == radius]
            v = np.array([r["max_err"] for r in group])
            stats.append(dict(source=source, radius=radius, count=len(v), median=np.median(v),
                              q95=np.quantile(v, .95), worst=max(v), below10=int(sum(v <= .1)),
                              closer_ipt=sum(r["gap"] < r["goal_gap"] for r in group)))
    write_csv(a.out/"windows.csv", stats)
    print(len(base), len(line), len(stats), flush=True)


if __name__ == "__main__":
    main()
