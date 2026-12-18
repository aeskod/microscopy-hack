"""Full independent IPT roots and STM signals on a horizontal line in the analytic strip."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from cascade_science.ipt_contour import Line
from cascade_science.ipt_contour_root import Edges, Equilibrium, fields_from_row
from cascade_science.radial import Hexagon
from cascade_science.radial_gpu import Integrator, channels
from cascade_science.thf_reference import Lattice, Model
from science_ipt_benchmarks import GRID
from science_ipt_ctcheck import read
from science_ipt_runs import CONTROL, KB, data_path, digest, json_dump, prepare
from science_ipt_stm import PANEL
from science_ipt_weights import write_csv


def references(folder):
    paths = [folder/name for name in ("run.json", "axis.npz", "steps.csv", "attempts.json")]
    cfg = json.loads(paths[0].read_text())["settings"]
    hashes = {str(path): digest(path) for path in paths}
    if cfg["model"] != CONTROL or cfg["length"] not in (0, 6) or cfg["broadening"] != 1.:
        raise ValueError("Wrong contour control or lattice")
    source = data_path()/"theory/ipt"/(CONTROL+".npz")
    with np.load(source, allow_pickle=False) as f:
        p = Model.from_params(json.loads(str(f["params_json"]))["thf"])
        if asdict(p) != cfg["material"]:
            raise ArithmeticError("Changed Hamiltonian")
    with np.load(paths[1], allow_pickle=False) as f:
        fields = f["fields"]
    rows = read(paths[2])
    if len(rows) != len(fields) or fields.shape[1:] != (2, 256):
        raise ValueError("Incomplete Matsubara reference")
    for i, (r, (g, s)) in enumerate(zip(rows, fields, strict=True)):
        if (int(r["index"]) != i or float(r["ds"]) > 3.e-7 or float(r["charge_error"]) > 1.e-8
                or abs(g[0]-complex(float(r["gf0_re"]), float(r["gf0_im"]))) > 1.e-11
                or abs(s[0]-complex(float(r["sigma0_re"]), float(r["sigma0_im"]))) > 1.e-11):
            raise ValueError("Incorrect frequency pairing")
    obs = data_path()/PANEL
    hashes.update({str(path): digest(path) for path in [source, obs]})
    with np.load(obs, allow_pickle=False) as f:
        b = f["bias"]
        bias = b[abs(b) <= 36].astype(float)
    return p, cfg, hashes, rows, fields, bias


def rules(p, length, order):
    if length:
        lat = Lattice.build(p, length)
        return lat, Integrator(p, length=length)
    lat = Integrator(p, order=order)
    lat.variance = Hexagon(p, order).variance
    return lat, Integrator(p, order=2*order)


def posterior(ans, q, high, kernel, bias, ref, actual, window):
    eq = ans.eq
    nu = float(ref["nu"])
    line = q.line
    v = high.traces(line.z+eq.shift-ans.s, line.z+eq.mc+1j*eq.gamma)
    z = channels(v)
    fresh = np.array([z[:, 0], (2*z[:, 1]+z[:, 3]+z[:, 4])/4])
    kdiff = np.max(abs(fresh-[ans.g, ans.gc]))
    field = np.array([ans.g, ans.s])
    back = window.matsubara(field, [1., eq.mass], actual.shape[1])
    other = q.window.matsubara(field, [1., eq.mass], actual.shape[1])
    tails = abs(other-back).max(axis=1)
    d = abs(other-actual)
    static = [eq, ans.g, ans.gc, ans.g0, ans.s]
    dt = abs(q.traces(q.window, *static)[0]-q.traces(window, *static)[0])
    # Recompute both the Dyson update and occupations with the high k rule.
    gf, gc = fresh
    g0 = 1/(1/gf+ans.s-eq.shift+eq.mt)
    s2, diag = eq.kernel.evaluate(g0)
    update = eq.mass*s2/(diag["q"]+eq.den*s2)
    (nf, nc, n0, sg), _ = q.traces(q.window, eq, gf, gc, g0, ans.s)
    defect = np.array([nf-eq.n, 8*nf+16*nc-12-nu, n0-nf, nf*nf+sg/(7*q.model.u)-eq.pair])
    signal = -(kernel@z).imag
    f, a, cross, plus, minus = signal.T
    ev = (f+a-np.hypot(f-a, np.sqrt(2.)*cross))/2
    low = min(ev.min(), plus.min(), minus.min())
    basic = np.array([4*f, 2*(2*a+plus+minus)])
    alt = line.response(bias[::7], beta=1/(KB*6.), nodes=96)
    instrument = np.max(abs(signal[::7]+(alt@z).imag))
    row = dict(kdiff=kdiff, posterior_ds=max(abs(update-ans.s)), posterior_static=max(abs(defect)),
               delta_mu=eq.mu-float(ref["mu"]), delta_mf=eq.mf-float(ref["mu_f"]),
               delta_pair=eq.pair-float(ref["pair"]), delta_mt=eq.mt-float(ref["mt"]),
               delta_vf=ans.x[0]-float(ref["vf"]), delta_g=d[0].max(), delta_sigma=d[1].max(),
               g0_delta=d[0, 0], s0_delta=d[1, 0], edge_g=tails[0], edge_sigma=tails[1],
               edge_n=max(dt[:3]), edge_sg=dt[3], min_signal=low, lockin=instrument)
    return row, dict(x=ans.x, sigma=ans.s, back=other, channels=signal, trace=basic)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("axis", type=Path)
    ap.add_argument("--targets", type=float, nargs="+", default=GRID.tolist())
    ap.add_argument("--height", type=float, default=.9375)
    ap.add_argument("--step", type=float, default=.125)
    ap.add_argument("--width", type=float, default=768.)
    ap.add_argument("--pad", type=int, default=3)
    ap.add_argument("--order", type=int, default=32)
    ap.add_argument("--radial", type=int, default=320)
    ap.add_argument("--edge", type=int, default=12)
    ap.add_argument("--tail", type=int, default=10)
    ap.add_argument("--initial", choices=["perturb", "static", "zero"], default="perturb")
    ap.add_argument("--static", type=float, default=5.e-10)
    ap.add_argument("--tol", type=float, default=3.e-9)
    ap.add_argument("--iterations", type=int, default=160)
    ap.add_argument("--depth", type=int, default=5)
    a = ap.parse_args()
    p, cfg, hashes, rows, fields, bias = references(a.axis)
    if (not 48 <= a.radial <= 2048 or not set(a.targets) <= set(GRID)
            or len(set(a.targets)) != len(a.targets)):
        ap.error("Invalid radial rule or filling range")
    temp, length = cfg["temperature"], cfg["length"]
    line = Line(1/(KB*temp), a.height, a.step, a.width, a.pad, a.order)
    lat, check = rules(p, length, a.radial)
    q = Equilibrium(line, lat, p, order=a.tail, edge=a.edge)
    other = Edges(line, 12 if a.tail == 10 else 10, .75)
    kernel = line.response(bias, beta=1/(KB*6.))
    start = np.array([.005, .02, .015, .003]) if a.initial != "static" else np.zeros(4)
    controls = dict(static_tol=a.static, tol=a.tol, steps=a.iterations, depth=a.depth)
    prepare(a.out, model=cfg["model"], material=cfg["material"], inputs=hashes, temperature=temp,
            length=length, radial=a.radial if not length else None, rms=1., instrument=6., contour=asdict(line),
            edge=a.edge, tail=a.tail, initial=a.initial, perturbation=start.tolist(), controls=controls,
            streams=None, targets=a.targets, axis=str(a.axis))
    accepted, failed, histories = [], [], []
    for r in rows:
        nu, j, idx = float(r["nu"]), int(r["start"]), int(r["index"])
        if nu not in a.targets:
            continue
        keys = dict(nu=nu, start=j, ref=idx, excluded=r["excluded"])
        x = fields_from_row(r)+start
        s = np.zeros_like(line.z) if a.initial == "zero" else None
        try:
            ans, log, jac = q.solve(nu, x, s, **controls)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            failed.append(dict(keys, reason=str(exc)))
            print(nu, j, "failed", str(exc), flush=True)
            continue
        check_row, array = posterior(ans, q, check, kernel, bias, r, fields[idx], other)
        row = dict(keys, steps=len(log), inner=sum(it["iterations"] for it in log),
                   max_static=max(abs(ans.residual)), **ans.record(), **check_row)
        if not np.isfinite([float(v) for k, v in row.items() if k != "excluded"]).all():
            raise ArithmeticError("Non-finite posterior")
        file = a.out/f"root{idx:03d}.npz"
        np.savez_compressed(file, bias=bias, residual=ans.residual, **array)
        ok = bool(row["excess"] < 0 and row["min_signal"] >= -1.e-11 and row["kdiff"] < 1.e-8
                  and row["posterior_ds"] < 1.e-6 and row["posterior_static"] < 1.e-7
                  and row["delta_g"] < 1.e-7 and row["delta_sigma"] < 1.e-4 and abs(row["delta_mu"]) < 1.e-5)
        accepted.append(dict(row, passed=ok, file=file.name, sha256=digest(file)))
        histories.extend(dict(keys, probe=i, **entry) for i, entry in enumerate(log))
        print(nu, j, ok, row["inner"], *[f"{row[k]:.4g}" for k in
              ("delta_mu", "delta_sigma", "delta_g", "posterior_ds", "edge_sg", "kdiff")], flush=True)
    json_dump(a.out/"failed.json", failed)
    if not accepted:
        raise ArithmeticError("No finite answers")
    write_csv(a.out/"roots.csv", accepted)
    write_csv(a.out/"iterations.csv", histories)
    print(len(accepted), sum(x["passed"] for x in accepted), len(failed), flush=True)


if __name__ == "__main__":
    main()
