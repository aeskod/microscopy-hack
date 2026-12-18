"""Uniform model with two split f quartets and charge transfer to c bands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from cascade_science.static_thf import KB, Material, Quartets, Static
from science_ipt_entropy_data import FILES, HASH, ROOT, series
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv


P = Material()
MATERIALS = {
    "v3": P,
    "v1": replace(P, c=7011., cp=-5017., mp=-4578., mf=4252., s=-1, m=-3.7, v=-4300.),
    "unsplit": replace(P, strain=0.),
    "equal": replace(P, wa=P.w, wb=P.w),
    "angle": replace(P, l=4*np.pi*60*4*P.density),
    "no_w": replace(P, wa=0., wb=0.),
}
TARGETS = dict(zhang_b=[7.15, 11.46, 12.76, 15.9, 20.19, 24.39, 28.47, 31.96, 35.45, 40.8, 60.],
               zhang_c=[7.15, 11.46, 12.76, 15.9, 20.19, 24.39, 28.47, 31.96, 35.45, 40.8],
               saito=[8., 12., 16., 20., 26., 32., 40., 59.],
               rozen=[4.505, 6.009, 8.794, 12.407, 15.225])
GRID = np.arange(41)/10


def select(data):
    traces = {}
    for name, requested in TARGETS.items():
        for match in requested:
            s = min(data[name], key=lambda item: abs(item.t-match))
            if abs(s.t-match) > .5:
                raise ValueError("Missing temperature")
            traces[name, s.t] = s
    return traces


def run(task):
    material, order, temp = task
    spec = MATERIALS[material]
    static = Static(spec, order)
    cell = Quartets(KB*temp, spec.u, spec.splitting)
    rows = []
    for nu in GRID:
        sol = static.solve(nu, temp)
        baseline = cell.fixed(nu)
        rows.append(dict(material=material, order=order, **asdict(sol),
                         atom=None if nu == 4 else baseline.mu-spec.l*nu,
                         s_atom=baseline.entropy, f_atom=baseline.free))
    return rows


def metrics(group, pred, y, nu, tag, control):
    h = pred-y
    e = np.diff(h)
    # The repeated-temperature predictor has a well-defined error even at neutrality.
    return dict(**group, metric=tag, prediction=control, n=len(y), start=nu[0], end=nu[-1],
                rmse=np.mean(h*h)**.5, increments=np.mean(e*e)**.5,
                maximum=np.max(abs(h)), centered=np.std(h),
                contrast=pred[1]-2*pred[3]+pred[5], data_contrast=y[1]-2*y[3]+y[5],
                at7=pred[7], data_at7=y[7])


def score(traces, predictions, order, base):
    reports = []
    for dataset, levels in base.items():
        between = sorted(t for k, t in traces if k == dataset and levels[0] <= t <= levels[1])
        if len(between) < 2:
            continue
        for m in sorted({name for name, _ in predictions}):
            pairs = [t for t in between if (m, t) in predictions]
            if not pairs:
                continue
            for side in ([1] if dataset.startswith("zhang") else [1, -1]):
                selected = [traces[dataset, t] for t in between]
                nu = GRID[GRID <= min([3.8]+[max(side*c.x) for c in selected])]
                columns = [side*c.relative(side*nu) for c in selected]
                for i, (temp, col) in enumerate(zip(between, columns, strict=True)):
                    key = dict(dataset=dataset, material=m, side=side, order=order, temp=temp,
                               cold=between[0], hot=between[-1])
                    if temp not in pairs:
                        continue
                    r = predictions[m, temp][:len(nu)]
                    for method, field in (("thf", "observable"), ("cell", "atom")):
                        model = np.array([p[field] for p in r])
                        model -= model[0]
                        reports.append(metrics(key, model, col, nu, "absolute", method))
                        if not i or between[0] not in pairs:
                            continue
                        cold = np.array([p[field] for p in predictions[m, between[0]][:len(nu)]])
                        du = model-(cold-cold[0])
                        reports.append(metrics(key, du, col-columns[0], nu, "shift", method))
                    if not i:
                        continue
                    reports.append(metrics(key, np.zeros_like(col), col-columns[0], nu, "shift", "hold"))
                    if i != len(between)-1:
                        w = (temp-between[0])/(between[-1]-between[0])
                        reports.append(metrics(key, w*(columns[-1]-columns[0]), col-columns[0],
                                               nu, "shift", "interpolate"))
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--materials", nargs="+", default=["v3"], choices=MATERIALS)
    p.add_argument("--orders", nargs="+", type=int, default=[9, 13])
    p.add_argument("--temperatures", choices=("all", "primary", "main", "stm"), default="all")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    traces = select(series(args.root))
    base = dict(zhang_b=(11., 41.), zhang_c=(11., 41.), saito=(12., 40.), rozen=(4.5, 15.3))
    primary = {key: sorted(t for k, t in traces if key == k and low <= t <= high)
               for key, (low, high) in base.items()}
    pairs = {t for v in primary.values() for t in (v[0], v[-1])}
    if args.temperatures == "all":
        temps = {t for _, t in traces}
    elif args.temperatures == "primary":
        temps = pairs
    elif args.temperatures == "main":
        temps = {primary["zhang_b"][i] for i in (0, -1)}
    else:
        temps = {6., 11.6}
    prepare(args.out, files=FILES, zhang_xlsx=HASH, seed=None, grid=GRID.tolist(),
            materials={m: asdict(MATERIALS[m]) for m in args.materials}, orders=args.orders,
            temperatures=sorted(temps), windows=primary)
    reports, rows, checks = [], [], []
    reference = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n in args.orders:
            predictions = {}
            jobs = [(m, n, t) for m in args.materials for t in sorted(temps)]
            for (m, _, t), result in zip(jobs, pool.map(run, jobs), strict=True):
                rows.extend(result)
                predictions[m, t] = result
                if reference:
                    prior = reference[m, t]
                    for field in ("observable", "x", "sf", "sc", "free"):
                        err = abs(np.array([a[field]-b[field]
                                            for a, b in zip(result, prior, strict=True)]))
                        checks.append(dict(material=m, temp=t, field=field, order=n,
                                           prior=prior[0]["order"], nu=GRID[err.argmax()],
                                           maximum=err.max(), rmse=np.mean(err*err)**.5))
                print(m, n, t, len(result), min(r["curvature_lower"] for r in result), flush=True)
            reports.extend(score(traces, predictions, n, base))
            reference = predictions
            write_csv(args.out/f"states{n}.csv", [r for r in rows if r["order"] == n])
    if reports:
        write_csv(args.out/"metrics.csv", reports)
    if checks:
        write_csv(args.out/"convergence.csv", checks)
    json_dump(args.out/"digest.json", {f.name: digest(f) for f in sorted(args.out.glob("*.csv"))})


if __name__ == "__main__":
    main()
