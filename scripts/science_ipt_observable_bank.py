"""Calibrated observables for the published, replayed and device-temperature spectra.

Convolution is performed on each original mesh before any sampling in energy.
Each processed file has the same slots, with explicit absent and replay masks.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.signal import fftconvolve

from cascade_science.thermal_filter import instrument
from science_ipt_resolution_atlas import (STEPS, classify, load, locate, read_json, require,
                                          rows, unique)
from science_ipt_runs import KB, data_path, digest, json_dump, prepare
from science_ipt_stm import kernel
from science_ipt_weights import write_csv

NU = np.arange(39)/10
ENERGY = np.arange(-480, 481)/4
INSTRUMENTS = {"p116": (11.6, 1.), "p6": (6., 1.)}


def fwhm(temp, rms):
    """Resolution in energy. The lock-in modulation is quoted as rms."""
    if temp <= 0 or rms < 0:
        raise ValueError("Check energy units")
    def f(x):
        return float(instrument(np.asarray(x), 1/(temp*KB), rms, nodes=128))
    return 2*brentq(lambda x: f(x)-.5*f(0.), 0., 14*temp*KB+4*rms)


def spectra(w, af, ac, temp):
    data = np.stack([af, ac], axis=1).astype(float, copy=False)
    dw = w[1]-w[0]
    if not (np.array_equal(w, np.arange(-300, 300+dw, dw)) and np.isfinite(data).all()
            and data.shape[-1] == len(w)):
        raise ValueError("Nonfinite spectra or incompatible band edges")
    sample = np.searchsorted(w, ENERGY)
    if not np.array_equal(w[sample], ENERGY):
        raise ValueError("No exact common subgrid")
    fd = .5*(1-np.tanh(.5*w/(KB*temp)))
    # The two diagonal traces are per spin, summed over both valleys.
    charge = 2*dw*((af+ac)@fd)+16/(np.pi*w[-1])-12
    weights = np.trapezoid(data, w, axis=-1)/np.array([4., 8.])
    result = dict(weight=weights, attained=charge)
    for key, (temperature, rms) in INSTRUMENTS.items():
        response = kernel(dw, temperature, rms)
        # Crop only after allowing a whole finite convolution support on both sides.
        pad = len(response)//2
        i, j = sample[0]-pad, sample[-1]+pad+1
        if i < 0 or j > len(w):
            raise ValueError("Window too short")
        y = fftconvolve(data[:, :, i:j], response[None, None, :], axes=-1, mode="valid")
        result[key] = y[:, :, sample-sample[0]]
        # Also sum directly at zero for every energy mesh.
        mid = len(w)//2
        direct = data[:, :, mid-pad:mid+pad+1]@response
        if not np.allclose(result[key][:, :, len(ENERGY)//2], direct, rtol=1.e-11, atol=1.e-13):
            raise ArithmeticError("Aliasing or centering error")
    return result


def release(path):
    with np.load(path, allow_pickle=False) as z:
        q = np.round(z["nu"], 1)
        if (np.max(abs(q-z["nu"])) >= 1.e-4 or min(np.diff(q)) <= 0 or
                float(z["T_K"]) != 11.6 or "mean field lmf" not in str(z["solver"])):
            raise ValueError("Wrong source axis or model")
        keep = q <= NU[-1]
        grid = q[keep]
        data = spectra(z["w"], z["A_f"][keep].astype(float), z["A_c"][keep].astype(float), 11.6)
        n = z["n_f"][keep]
        pars = str(z["params_json"])
        import json
        p = json.loads(pars)["thf"]
        vf = 8*n-4
        mc = z["mu"][keep]-p["WAV"]*vf-p["V"]*(z["nu"][keep]-vf)
        data.update(nf=n, mu_c=mc, mu=z["mu"][keep])
        if max(abs(data["attained"]-z["nu"][keep])) >= 2.e-5:
            raise ValueError("Released filling and spectral charge disagree")
    return set(q), pars, grid, data


def compact(states, table, temp):
    grid = np.array(sorted(x for x in states if x in NU))
    if not len(grid):
        return grid, {}
    records = [table[x] for x in grid]
    base = states[grid[0]][0]
    if any(not np.array_equal(base, states[x][0]) for x in grid):
        raise ValueError("Mesh changed within a map")
    af, ac = [np.stack([states[x][k] for x in grid]) for k in (1, 2)]
    result = spectra(base, af, ac, temp)
    for key in ("mu", "mu_c", "nf", "margin", "ds", "dd", "charge_error"):
        result[key] = np.array([float(r[key]) for r in records])
    checks = [classify(r, x) for r, x in zip(records, result["attained"], strict=True)]
    result["verified"] = np.array([c["verified"] for c in checks], bool)
    if max(abs(abs(result["attained"]-grid)-result["charge_error"])) > 1.e-9:
        raise ArithmeticError("Replayed charge and spectra disagree")
    return grid, result


def device(path, config, temp, model, expected, params, hashes):
    t = config[model]
    p = Path(t["source"])
    if not p.is_dir():
        p = path/model
    status = read_json(p/"status.json")
    for file in ("params.json", "status.json", "source.json"):
        hashes[str(p/file)] = digest(p/file)
    require((p/"params.json").read_text() == params and hashes[str(p/"status.json")] == t["sha"]
            and read_json(p/"source.json") == {model+".npz": expected}, p)
    if not status["saved"]:
        return np.empty(0), {}
    for file, field in (("states.npz", "saved"), ("replay.csv", "replay")):
        hashes[str(p/file)] = digest(p/file)
        require(hashes[str(p/file)] == status[field], p)
    table = unique(rows(p/"replay.csv"))
    with np.load(p/"states.npz", allow_pickle=False) as z:
        w, targets, f, c = (z[k] for k in ("w", "nu", "af", "ac"))
        require(list(targets) == list(table) and all(r["model"] == model and int(r["index"]) == i
                for i, r in enumerate(table.values())), p)
        return compact({x: (w, a, b) for x, a, b in zip(targets, f, c, strict=True)}, table, temp)


def save(out, level, name, grid, result, temp):
    if not set(grid) <= set(NU):
        raise ValueError("Unexpected filling")
    present = np.isin(NU, grid)
    if not np.array_equal(NU[present], grid):
        raise ValueError("Missing or duplicate sample")
    full = dict(present=present, verified=np.zeros(len(NU), bool))
    for key in ("attained", "weight", "nf", "mu", "mu_c", "margin", "ds", "dd", "charge_error",
                *INSTRUMENTS):
        shape = (2, len(ENERGY)) if key in INSTRUMENTS else (2,) if key == "weight" else ()
        full[key] = np.full((len(NU), *shape), np.nan)
    for key, values in result.items():
        if not np.isfinite(values).all():
            raise ArithmeticError(f"Invalid {key} at {name}")
        full[key][present] = values
    path = out/level/(name+".npz")
    np.savez(path, model=name, level=level, T=temp, nu=NU, w=ENERGY, **full)
    return dict(model=name, level=level, T=temp, present=int(present.sum()),
                verified=None if level == "archive" else int(full["verified"].sum()),
                sha=digest(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--device", type=Path, nargs="+", help="One or more device-temperature runs")
    ap.add_argument("--only", nargs="+", choices=["archive", *STEPS])
    a = ap.parse_args()
    root = data_path()/"theory/ipt"
    models = {p.stem: digest(p) for p in sorted(root.glob("*.npz"))}
    require(len(models) == 86, "Incomplete atlas")
    index = {r["name"]: r for r in rows(root/"index.csv")}
    require(index.keys() == models.keys(), "Inconsistent model names")
    levels = [p.name for p in a.device] if a.device else a.only or ["archive", *STEPS]
    if len(levels) != len(set(levels)) or a.device and a.only:
        raise ValueError("Specify distinct device runs or existing levels")
    prepare(a.out, models=models, levels=levels, instruments=INSTRUMENTS, seed=None,
            resolution={k: fwhm(*v) for k, v in INSTRUMENTS.items()})
    files = {str(root/"index.csv"): digest(root/"index.csv")}
    write_csv(a.out/"models.csv", [index[k] for k in models])
    runs = {}
    if not a.device:
        folders = locate(a.root, read_json(a.out/"run.json"), files)
    else:
        for p in a.device:
            settings = read_json(p/"run.json")["settings"]
            files[str(p/"run.json")] = digest(p/"run.json")
            files[str(p/"timings.csv")] = digest(p/"timings.csv")
            config = {r["model"]: r for r in rows(p/"timings.csv")}
            require(config.keys() == models.keys() and settings["hashes"] == models
                    and settings["grid"] == [0., 3.8, .1] and settings["sample_len"] == 6, p)
            runs[p.name] = (p, config, settings["T"])
    for k in levels:
        (a.out/k).mkdir()
    table = []
    for j, name in enumerate(models, 1):
        ref, params, x, release_data = release(root/(name+".npz"))
        for level in levels:
            t = 11.6
            if level == "archive":
                grid, values = x, release_data
            elif level in runs:
                folder, config, t = runs[level]
                grid, values = device(folder, config, t, name, models[name], params, files)
            else:
                record, raw = load(folders[name][level], level, params, ref, models[name], files)
                states = {v: (z.w, z.af, z.ac) for v, z in raw.items()}
                grid, values = compact(states, record, t)
                del raw, states
            table.append(save(a.out, level, name, grid, values, t))
        print(j, name, flush=True)
    json_dump(a.out/"inputs.json", files)
    write_csv(a.out/"records.csv", table)
    for level in levels:
        batch = [r for r in table if r["level"] == level]
        print(level, sum(r["present"] for r in batch), sum(r["verified"] or 0 for r in batch))
    print("FWHM", {k: fwhm(*v) for k, v in INSTRUMENTS.items()})


if __name__ == "__main__":
    main()
