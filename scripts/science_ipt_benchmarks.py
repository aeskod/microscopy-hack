"""Compare like observables with Rai CT-QMC and Zhang planar tunneling data."""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from cascade_science.ipt_reference import pair_min
from science_ipt_axis import verified, QMC_HASHES
from science_ipt_runs import CONTROL, data_path, digest, prepare, json_dump
from science_ipt_weights import write_csv

GRID = np.arange(39)/10
ZHANG = "experiment/zhang2026/fig2c_mu.npz"


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


@dataclass
class Curve:
    ok: np.ndarray
    mu: np.ndarray
    nf: np.ndarray
    pair: np.ndarray
    mu_alt: np.ndarray


def curve(file, v=48.33, w=47.12):
    with file.open() as f:
        table = {round(float(r["nu"]), 4): r for r in csv.DictReader(f)}
    ok = np.array([x in table and table[x].get("verified", "True") == "True" for x in GRID])

    def col(k, fallback="nan"):
        return np.array([float(table.get(x, {}).get(k, fallback)) for x in GRID])
    n = np.where(np.isfinite(col("nf")), col("nf"), col("n"))
    mu, primary = col("mu"), col("mu_c")
    alt = np.where(np.isfinite(mu), mu-v*GRID, primary+(w-v)*(8*n-4))
    return Curve(ok, primary, 8*n, col("pair"), alt)


def released():
    with np.load(data_path() / "theory/ipt" / (CONTROL+".npz"), allow_pickle=False) as f:
        p = json.loads(str(f["params_json"]))["thf"]
        v = p["V"]
        if not np.allclose(f["nu"], GRID, atol=.0001, rtol=0):
            raise ValueError("The released points are incomplete or off the grid")
        mf = 8*f["n_f"].astype(float)
        alt = f["mu"].astype(float)-v*f["nu"]
        return Curve(np.ones(len(GRID), bool), alt+(v-p["WAV"])*(mf-4),
                     mf, np.full(len(GRID), np.nan), alt), v


def rai(qmc, beta, achieved=False):
    name = "Fig5.zip" if beta == 1 else "Fig7.zip"
    with ZipFile(verified(qmc, name)) as archive:
        file = "Fig5/data_occupations.dat" if beta == 1 else f"Fig7/data_occupations_beta_{beta}.dat"
        a = np.loadtxt(archive.open(file))
        d = None if beta != 1 else np.loadtxt(archive.open("Fig5/zeta_and_docc.dat"))
    if a.shape[1] != 7 or np.max(abs(a[:, 5]-a[:, 2:5].sum(axis=1))) > 1e-9:
        raise ValueError("Unexpected occupations in the QMC reference")
    cap = a[:, 1]-47.12*(a[:, 2]-4)-48.33*(a[:, 3]+a[:, 4]-8)
    if abs(cap-a[:, 6]).max() > 1e-8:
        raise ValueError("Incompatible capacitor convention")
    x = a[:, 5 if achieved else 0]-12
    if np.any(np.diff(x) <= 0):
        raise ValueError("Reference axis must increase")

    def sample(y):
        return np.interp(GRID, x, y, left=np.nan, right=np.nan)
    stats = dict(count=len(a), max_delta=abs(a[:, 0]-a[:, 5]).max(), cap_error=abs(cap-a[:, 6]).max())
    if d is not None:
        if not np.allclose(d[:, 0], a[:, 0]):
            raise ValueError("Unexpected double occupancy axis")
        stats.update(min_margin=float((d[:, 2]-pair_min(a[:, 2]/8)).min()))
    return Curve((GRID >= x.min()) & (GRID <= x.max()), sample(a[:, 6]), sample(a[:, 2]),
                 sample(d[:, 2]) if d is not None else np.full(len(GRID), np.nan),
                 sample(a[:, 1]-48.33*(a[:, 5]-12))), stats


def masks(curves, ref):
    common = np.logical_and.reduce([c.ok for c in curves.values()]) & ref
    for key, c in curves.items():
        full = np.isfinite(c.mu) & ref
        yield key, c, (("available", full), ("verified", full & c.ok), ("common", full & common))


def qmc_rows(curves, qmc, beta, details):
    for achieved in (False, True):
        ref, _ = rai(qmc, beta, achieved)
        for k, a, sets in masks(curves, ref.ok):
            if not achieved:
                for j in np.flatnonzero(ref.ok & np.isfinite(a.mu)):
                    details.append(dict(beta=beta, name=k, nu=GRID[j], ok=a.ok[j],
                                        mu=a.mu[j], n_f=a.nf[j], pair=a.pair[j], ref_mu=ref.mu[j],
                                        ref_n_f=ref.nf[j], ref_pair=ref.pair[j]))
            for group, sel in sets:
                for part, region in [("all", GRID <= 3.8), ("first", GRID <= 1.),
                                     ("higher", GRID > 1.), ("thermal", (GRID >= .1) & (GRID <= 1.9))]:
                    use = sel & region
                    if not use.any():
                        continue
                    err = a.mu[use]-ref.mu[use]
                    yield dict(model=k, beta=beta, achieved=achieved, group=group, region=part,
                               count=int(use.sum()), mu_rmse=rms(err), max_mu=abs(err).max(),
                               mu_bias=err.mean(), Nf_rmse=rms(a.nf[use]-ref.nf[use]),
                               pair_rmse=rms(a.pair[use]-ref.pair[use]) if beta == 1 else None,
                               pair_violations=int(np.sum(a.pair[use] < pair_min(a.nf[use]/8)-1e-5)))


def zhang_rows(curves, details):
    with np.load(data_path() / ZHANG, allow_pickle=False) as f:
        temps, axis, data = f["T_K"], f["nu"], f["mu_meV"]
    if (axis[0] > 0 or axis[-1] < GRID[-1] or not np.all(np.diff(axis) > 0)
            or data.shape != (len(temps), len(axis)) or not np.isfinite(data).all()):
        raise ValueError("Unexpected Fig. 2c")
    i = np.argmin(abs(temps-11.6))
    for j in (i, i-1, i+1):
        y = np.interp(GRID, axis, data[j])
        y = y-y[0]
        for key, a, sets in masks(curves, np.ones(len(GRID), bool)):
            for metric, x in (("Wf+Vc", a.mu), ("Vnu", a.mu_alt)):
                x = x-x[0]
                if j == i and metric == "Wf+Vc":
                    for t in np.flatnonzero(np.isfinite(x)):
                        details.append(dict(T=temps[j], model=key, nu=GRID[t], ok=a.ok[t],
                                            mu=x[t], mu_alt=a.mu_alt[t]-a.mu_alt[0], data=y[t]))
                for group, use in sets:
                    if not use[0] or use.sum() < 6:
                        continue
                    # A linear through-origin predictor learned on other filling blocks.
                    baseline = np.zeros_like(GRID)
                    for test in np.array_split(np.arange(len(GRID)), 5):
                        train = use & ((np.arange(len(GRID)) < test[0]-1) |
                                       (np.arange(len(GRID)) > test[-1]+1))
                        baseline[test] = GRID[test]*(GRID[train]@y[train])/(GRID[train]@GRID[train])
                    adj = use[1:] & use[:-1]
                    yield dict(model=key, T=temps[j], metric=metric, group=group, count=int(use.sum()),
                               rmse=rms((x-y)[use]), max_error=max(abs((x-y)[use])),
                               bias=(x-y)[use].mean(), linear_cv=rms((baseline-y)[use]),
                               differences=int(adj.sum()), dmu_rmse=rms(np.diff(x-y)[adj]),
                               flat_dmu_rmse=rms(np.diff(y)[adj]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--axis", type=Path, default=Path("outputs/axis2"))
    ap.add_argument("--replay", type=Path, default=Path("outputs/replay"))
    ap.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    ap.add_argument("--ct", type=Path, help="Include completed CT-HYB scans from the study")
    a = ap.parse_args()
    archive, v = released()
    inputs = {ZHANG: digest(data_path()/ZHANG), CONTROL: digest(data_path()/"theory/ipt"/(CONTROL+".npz"))}
    refs, details, rows = {}, [], []

    def read(file, coef=48.33, w=47.12):
        inputs[str(file)] = digest(file)
        return curve(file, coef, w)

    def saved(folder, coef=48.33):
        entries = sorted((a.replay / folder).glob("*.csv"))
        if not entries:
            raise ValueError(f"No replay for {folder}")
        return {folder+"/"+f.stem: read(f, coef) for f in entries}

    for beta, axes, sweeps in [(1, ["rai", "qmc", "qmc1", "qmc_local", "qmcback"],
                                      ["rai", "rai_k15", "rai_k45", "rai_fine"]),
                               (.25, ["thermal_025"], ["beta0.25"]),
                               (.1, ["thermal_01"], ["beta0.1"])]:
        refs[str(beta)] = rai(a.qmc, beta)[1]
        series = {k: read(a.axis / k / "axis.csv") for k in axes}
        for name in sweeps:
            series.update(saved(name))
        if a.ct and beta == 1:
            series["ct_rai"] = read(a.ct/"rai/scan.csv")
        rows.extend(qmc_rows(series, a.qmc, beta, details))
    obs = {"archive": archive, **{k: read(a.axis/k/"axis.csv", v) for k in
                                 ("control", "back", "local", "fine", "zero_c")}}
    for tag in ("control", "medium_fine", "resolved_fine", "eta_low", "large_k"):
        obs.update(saved(tag, v))
    if a.ct:
        obs["ct_control"] = read(a.ct/"control/scan.csv", v, 47.955)
    zpoints = []
    ztable = list(zhang_rows(obs, zpoints))
    prepare(a.out, qmc_sources=QMC_HASHES, inputs=inputs)
    write_csv(a.out/"qmc.csv", rows)
    write_csv(a.out/"qmc_points.csv", details)
    write_csv(a.out/"zhang.csv", ztable)
    write_csv(a.out/"zhang_points.csv", zpoints)
    json_dump(a.out/"reference.json", refs)


if __name__ == "__main__":
    main()
