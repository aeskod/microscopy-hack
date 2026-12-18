"""Wong device A, Fig. 1c. A low-energy observable with no analytic continuation of QMC."""
import argparse
import json
from pathlib import Path

import numpy as np

from cascade_science.thermal_filter import design, instrument
from cascade_science.thf_reference import Problem, State
from science_ipt_axis import configuration
from science_ipt_benchmarks import GRID, rms
from science_ipt_ctcheck import read, se
from science_ipt_runs import CONTROL, KB, data_path, digest, prepare, json_dump
from science_ipt_stm import PANEL
from science_ipt_weights import write_csv


def blocked(x, y, valid):
    """Held-out linear response with nonnegative gain and an additive offset."""
    idx = np.arange(len(x))
    pred, baseline, interp = (np.full_like(x, np.nan) for _ in range(3))
    gains = []
    for block in np.split(idx, 5):
        train = valid & ((idx < block[0]-1) | (idx > block[-1]+1))
        test = block[valid[block]]
        if not len(test):
            continue
        if train.sum() < 3:
            raise ValueError("Insufficient coverage in a training fold")
        a, b = x[train], y[train]
        xc = a-a.mean()
        gain = max(0., xc @ (b-b.mean())/(xc @ xc)) if xc @ xc else 0.
        gains.append(gain)
        pred[test] = b.mean()+gain*(x[test]-a.mean())
        baseline[test] = b.mean()
        interp[test] = np.interp(test, idx[train], b)
    def error(values):
        return rms((values-y)[valid])
    return dict(count=int(valid.sum()), rmse=error(pred), mean_rmse=error(baseline),
                linear_rmse=error(interp), gain_positive=sum(g > 0 for g in gains),
                folds=len(gains), skill=1-(error(pred)/error(baseline))**2,
                pearson=np.corrcoef(x[valid], y[valid])[0, 1]), pred


def axis(folder, nu, qmc, inputs):
    cfg = json.loads((folder/"run.json").read_text())["settings"]
    p, lat, hashes = configuration(cfg["model"], cfg["length"], qmc)
    if hashes != cfg["source_sha256"] or cfg["model"] != CONTROL or abs(cfg["beta"]*6*KB-1) > 1.e-12:
        raise ValueError("Wrong imaginary-axis parameters")
    table = {float(r["nu"]): r for r in read(folder/"axis.csv")}
    problem = Problem(p, lat, cfg["beta"], cfg["size"], cfg["gamma"], cfg["convention"])
    gf, gc = [], []
    for x in nu:
        row = table[x]
        path = folder/f"nu_{x:+.4f}.npz"
        inputs[str(path)] = digest(path)
        with np.load(path) as z:
            state = State(float(z["vf"]), float(z["mu_c"]), float(z["mt"]), z["sigma"])
            _, replay = problem.step(x, state)
            if (row["converged"] != "True" or max(replay["ds"], 40*replay["dvf"]) > 3.e-7
                    or replay["charge_error"] > 1.e-8 or abs(replay["mu_c"]-float(row["mu_c"])) > 1.e-7):
                raise ArithmeticError(f"Imaginary-axis replay failed at {x}")
            zf = z["z"][:7]+float(row["mu_f"])-7*p.u*float(z["vf"])/8-z["sigma"][:7]
            zc = z["z"][:7]+float(row["mu_c"])+1j*cfg["gamma"]
            a, b = lat.green(zf, zc)
        if abs(a[0]-complex(float(row["gf0_re"]), float(row["gf0_im"]))) > 1.e-10:
            raise ValueError("Inconsistent lattice state")
        gf.append(a)
        gc.append(b)
    return np.array(gf), np.array(gc)


def real_maps(root, inputs):
    path = data_path()/"theory/ipt"/(CONTROL+".npz")
    inputs[str(path)] = digest(path)
    with np.load(path) as z:
        params = str(z["params_json"])
        if not np.allclose(z["nu"], GRID, rtol=0., atol=1.e-4):
            raise ValueError("Unexpected released grid")
        yield "archive", z["w"], np.array([z["A_f"], z["A_c"]], float), np.ones(len(GRID), bool)
    for tag, check, engines in [("control", "control", ["cpu", "fp64"]),
                                 ("wong6stock", "wong6stock", ["cpu", "fp64", "mixed", "accelerated"]),
                                 ("wong6", "wong6_fine", ["fp64"])]:
        for engine in engines:
            file = root/"replay"/check/(engine+".csv")
            inputs[str(file)] = digest(file)
            table = {float(r["nu"]): r["verified"] == "True" for r in read(file)}
            spectra = []
            for x in GRID:
                path = root/"runs"/tag/engine/f"nu_{x:+.2f}.npz"
                inputs[str(path)] = digest(path)
                with np.load(path) as z:
                    if (str(z["params_json"]) != params or z["terms"].tolist() != ["lmf"] or
                            abs(float(z["T"])-(11.6 if tag == "control" else 6.)) > 1.e-9):
                        raise ValueError("Wrong material, terms or temperature")
                    if spectra and not np.array_equal(w, z["w"]):
                        raise ValueError("Inconsistent frequency grid")
                    w = z["w"]
                    g = -z["Gloc"].imag/np.pi
                    spectra.append([g[:, 8:].sum(axis=1), g[:, :8].sum(axis=1)])
            yield tag+"/"+engine, w, np.stack(spectra, axis=1), np.array([table[x] for x in GRID])


def ct_series(path, nu, inputs, retry=None):
    def table(folder, name):
        file = folder/"checks.csv"
        inputs[str(file)] = digest(file)
        rows = [r for r in read(file) if r["series"] == name]
        result = {}
        for r in rows:
            v = float(r["nu"])
            if v in result or v not in nu or r["input_archived"] != "True" or int(r["heldout"]) != 6:
                raise ValueError("Unexpected CT gate, missing inputs or duplicate checks")
            result[v] = (folder/f"{name}_{v:+.4f}.npz", r["verified"] == "True")
        return result

    chosen = table(path, "gates")
    replaced = []
    if retry:
        for x, (file, ok) in table(retry, "gates_retry").items():
            if x not in chosen or chosen[x][1]:
                raise ValueError("Only failed primary trajectories may be retried")
            if ok:
                chosen[x] = (file, ok)
                replaced.append(x)
    raw, lat, gc, ok = [], [], [], []
    for x in nu:
        if x not in chosen:
            raise ValueError(f"Cannot substitute a missing CT scan at {x}")
        source, good = chosen[x]
        inputs[str(source)] = digest(source)
        with np.load(source) as z:
            if len(z["green"]) != 6 or not np.allclose(z["z"][:7], 1j*np.pi*(2*np.arange(7)+1)*6*KB):
                raise ValueError("Wrong frequency grid")
            raw.append(z["green"][:, :7])
            lat.append(z["gf"][:7])
            gc.append(z["gc"][:7])
        ok.append(good)
    return np.array(raw), np.array(lat), np.array(gc), np.array(ok), replaced


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--ct", type=Path, default=Path("outputs/ctcheck_gates"))
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--no-ct", action="store_true", help="Diagnostic runs without CT-HYB")
    group.add_argument("--retry", type=Path, help="Use successful repeats only for failed primary scans")
    a = ap.parse_args()
    src = data_path()/PANEL
    inputs = {PANEL: digest(src)}
    with np.load(src) as z:
        gate, bias = z["gate"], z["bias"]
        ix, iy = (gate >= 2) & (gate <= 31), abs(bias) <= 36
        gate, bias = gate[ix], bias[iy]
        filters = {height: design(bias, 1/(KB*6), height=height) for height in (.13, .10, .16)}
        y = z["didv"].T[ix][:, iy].astype(float)
    nu = np.round((gate-.7)/9.48, 4)
    if not np.array_equal(gate, np.arange(2, 32)) or not np.isfinite(y).all():
        raise ValueError("Unexpected measurement grid")
    imag = {k: axis(a.root/"axis2"/k, nu, a.root/"qmc", inputs) for k in ("gates", "gates_back")}
    maps = list(real_maps(a.root, inputs))
    replaced = []
    if not a.no_ct:
        raw, lat, gc, good, replaced = ct_series(a.ct, nu, inputs, a.retry)
    stats, points, design_info = [], [], {}
    cache = {}
    for height, response in filters.items():
        obs = y @ response.weights
        design_info[str(height)] = dict(check=response.check(), coefficients=response.coefficients.tolist(),
                                        weights=response.weights.tolist(), mixture=response.mixture.tolist(),
                                        omega=response.omega.tolist())
        for r in (.1, 0.):
            sample, mask, error, approx = {}, {}, {}, {}
            for name, w, s, ok in maps:
                signal = s[0]+r*s[1]
                grid_key = (w.dtype.str, w.tobytes(), response.beta)
                if grid_key not in cache:
                    cache[grid_key] = instrument(w[:, None]-bias, response.beta, 1.)
                ideal = np.trapezoid(signal*response.target(w), w, axis=1)
                matched = np.trapezoid(signal*(cache[grid_key] @ response.weights), w, axis=1)
                sample[name] = np.interp(nu, GRID, ideal)
                approx[name] = np.interp(nu, GRID, matched-ideal)
                j = np.searchsorted(GRID, nu)
                mask[name] = ok[j] & ok[j-1]
            for name, (gf, c) in imag.items():
                sample[name] = response.imaginary(4*gf+8*r*c)
                mask[name] = np.ones(len(gate), bool)
            if not a.no_ct:
                shots = 4*response.imaginary(raw)
                error["ct_direct"] = se(shots.T)
                sample["ct_direct"] = shots.mean(axis=1)+8*r*response.imaginary(gc)
                sample["ct_lattice"] = response.imaginary(4*lat+8*r*gc)
                mask["ct_direct"] = mask["ct_lattice"] = good
            common = np.logical_and.reduce(list(mask.values()))
            main = ["wong6stock/cpu", "wong6stock/fp64"]
            if not a.no_ct:
                main.append("ct_direct")
            paired = np.logical_and.reduce([mask[k] for k in main])
            for name, x in sample.items():
                selections = dict(all=np.ones(len(gate), bool), verified=mask[name],
                                  common=common, paired=paired & mask[name])
                for group, use in selections.items():
                    if use.sum() < 6:
                        continue
                    metrics, pred = blocked(x, obs, use)
                    stats.append(dict(height=height, c=r, name=name, group=group, **metrics))
                    if group == "all":
                        for j in range(len(x)):
                            points.append(dict(height=height, c=r, name=name, nu=nu[j], gate=gate[j],
                                               observed=obs[j], ideal=x[j], heldout=pred[j],
                                               verified=mask[name][j], paired=paired[j], common=common[j],
                                               se_f=error[name][j] if name in error else None,
                                               mismatch=approx[name][j] if name in approx else None))
    prepare(a.out, inputs=inputs, bias=bias.tolist(), targets=nu.tolist(), replaced=replaced, seed=None)
    json_dump(a.out/"design.json", design_info)
    write_csv(a.out/"metrics.csv", stats)
    write_csv(a.out/"points.csv", points)


if __name__ == "__main__":
    main()
