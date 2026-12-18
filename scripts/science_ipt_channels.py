"""Generate the five independent local THF tunneling functions, including interference."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import fftconvolve

from cascade_science.thermal_filter import design
from cascade_science.thf_reference import Lattice
from cascade_science.tunneling import fixed, local, matrix
from science_ipt_axis import configuration
from science_ipt_benchmarks import GRID
from science_ipt_ctcheck import read
from science_ipt_runs import CONTROL, KB, data_path, digest, prepare
from science_ipt_stm import PANEL, kernel
from science_ipt_weights import write_csv

REAL = [("wong6stock", "cpu", "wong6stock"), ("wong6stock", "fp64", "wong6stock"),
        ("wong6", "fp64", "wong6_fine")]


def sample():
    with np.load(data_path()/PANEL) as f:
        gate = f["gate"][(f["gate"] >= 2) & (f["gate"] <= 31)]
        bias = f["bias"][abs(f["bias"]) <= 36]
    if not np.array_equal(gate, np.arange(2, 32)):
        raise ValueError("Unexpected gate axis")
    return gate, bias


def spectra(root, tag, engine, replay, energies, grid, response, p, lat, full, inputs):
    file = root/"replay"/replay/(engine+".csv")
    inputs[str(file)] = digest(file)
    table = {float(r["nu"]): r for r in read(file)}
    selector, values, filtered, errors = [], [], [], []
    for x in GRID:
        file = root/"runs"/tag/engine/f"nu_{x:+.2f}.npz"
        inputs[str(file)] = digest(file)
        with np.load(file) as z:
            if (z["terms"].tolist() != ["lmf"] or int(z["sample_len"]) != 6 or
                    not np.allclose([z["T"], z["gamma_c"], z["U"]], [6., 1., p.u], atol=1.e-8, rtol=0)):
                raise ValueError("Wrong measured state")
            rec = table[x]
            w = z["w"]
            n = np.trace(z["dm"][8:, 8:]).real/4
            zf = w+float(rec["mu_f"])-7*p.u*(n-.5)-z["sig"]
            zc = w+float(rec["mu_c"])+1j
            ref = z["Gloc"]
            g = local(lat, zf, zc, check=False)
            test = np.unique(np.searchsorted(w, [-40., -7., 0., 8., 40.]))
            a = local(full, zf[test], zc[test])
            diff = max(abs(g[test]-a).max(), abs(g[:, 0]-ref[:, 8:].mean(axis=1)).max(),
                       abs(g @ fixed()-ref[:, 8:].sum(axis=1)-.1*ref[:, :8].sum(axis=1)).max())
            if diff > 1.e-8:
                raise ArithmeticError(f"Wrong channel sum at {tag} {engine} {x} {diff}")
            s = -g.imag/np.pi
            blur = fftconvolve(s, kernel(w[1]-w[0])[:, None], mode="same", axes=0)
            values.append(interp1d(w, blur, axis=0, bounds_error=True)(energies))
            filtered.append(np.trapezoid(s*response.target(w)[:, None], w, axis=0))
            selector.append(rec["verified"] == "True")
            errors.append(dict(nu=x, verified=selector[-1], basis_error=diff,
                               min_eig=np.linalg.eigvalsh(matrix(s)).min()))
    ok = np.array(selector)
    idx = np.searchsorted(GRID, grid)
    return (interp1d(GRID, values, axis=0)(grid), interp1d(GRID, filtered, axis=0)(np.round(grid, 4)),
            ok[idx] & ok[idx-1], errors)


def imaginary(root, series, nu, response, p, full, inputs):
    if series in ("gates", "gates_back"):
        folder = root/"axis2"/series
        info = folder/"axis.csv"
        files = {float(r["nu"]): (folder/f"nu_{float(r['nu']):+.4f}.npz", r, True) for r in read(info)}
        inputs[str(info)] = digest(info)
    else:
        files = {}
        for origin, key in [("ctcheck_gates", "gates"), ("ct_retry_gates", "gates_retry")]:
            if origin == "ct_retry_gates" and series == "ct_primary":
                continue
            info = root/origin/"checks.csv"
            inputs[str(info)] = digest(info)
            for r in read(info):
                x = float(r["nu"])
                good = r["verified"] == "True"
                if r["series"] != key or r["input_archived"] != "True":
                    raise ValueError("Unexpected QMC source")
                if key == "gates_retry":
                    if files[x][2]:
                        raise ValueError("Substitution of verified point")
                    if not good:
                        continue
                files[x] = (info.parent/f"{key}_{x:+.4f}.npz", r, good)
    result, selector, diagnostics = [], [], []
    for x in np.round(nu, 4):
        file, r, ok = files[x]
        inputs[str(file)] = digest(file)
        with np.load(file) as a:
            z = a["z"][:7]
            if not np.allclose(z, 1j*response.omega, atol=1.e-12, rtol=0.):
                raise ValueError("Wrong temperature")
            if series.startswith("ct_"):
                n = float(r["raw_n"])
                f, c = a["gf"][:7], a["gc"][:7]
            else:
                n = .5+float(a["vf"])/8
                f = complex(float(r["gf0_re"]), float(r["gf0_im"]))
                c = None
            g = local(full, z+float(r["mu_f"])-7*p.u*(n-.5)-a["sigma"][:7], z+float(r["mu_c"])+1j)
            diff = max(abs(g[:, 0]-f).max(), abs(g @ fixed()-4*f-.8*c).max()) if c is not None else abs(g[0, 0]-f)
            if diff > 1.e-9:
                raise ArithmeticError(f"Unmatched channel at {series} {x} {diff}")
        value = response.imaginary(g.T)
        result.append(value)
        selector.append(ok)
        diagnostics.append(dict(nu=x, verified=ok, basis_error=diff, min_eig=np.linalg.eigvalsh(matrix(value)).min()))
    return np.array(result), np.array(selector), diagnostics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--imaginary-only", action="store_true")
    a = ap.parse_args()
    gate, bias = sample()
    grid = (gate-.7)/9.48
    # Add an exact symmetric grid to the measured bias samples, for the PH control.
    energies = np.unique(np.r_[bias, np.arange(-35, 36)])
    response = design(bias, 1/(6*KB), height=.13)
    inputs = {PANEL: digest(data_path()/PANEL)}
    storage = dict(gate=gate, bias=bias, energy=energies, weights=response.weights, nu=grid)
    p, lat, hashes = configuration(CONTROL, 6, a.root/"qmc")
    full = Lattice.build(p, 6, reduce=False)
    checks = []
    for name in ("gates", "gates_back", "ct_primary", "ct_retry"):
        values, valid, status = imaginary(a.root, name, grid, response, p, full, inputs)
        storage["zero_"+name], storage["ok_"+name] = values, valid
        checks.extend(dict(series=name, **r) for r in status)
        print(name, valid.sum(), min(r["min_eig"] for r in status), flush=True)
    if not a.imaginary_only:
        for tag, engine, replay in REAL:
            name = "refined" if tag == "wong6" else engine
            values, narrow, valid, status = spectra(a.root, tag, engine, replay, energies, grid, response,
                                                    p, lat, full, inputs)
            storage["curve_"+name], storage["zero_"+name], storage["ok_"+name] = values, narrow, valid
            checks.extend(dict(series=name, **r) for r in status)
            print(name, valid.sum(), min(r["min_eig"] for r in status),
                  max(r["basis_error"] for r in status), flush=True)
    prepare(a.out, inputs=inputs, hashes=hashes, height=.13, seed=None)
    np.savez_compressed(a.out/"signals.npz", **storage)
    write_csv(a.out/"checks.csv", checks)


if __name__ == "__main__":
    main()
