"""Frozen k error in the Wong window. Same bias samples and blocked folds as the STM comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from science_ipt_ctcheck import read
from science_ipt_real_mesh import METHODS
from science_ipt_runs import CONTROL, KB, data_path, digest, prepare
from science_ipt_stm import GRID, PANEL, instrument, kernel, predict
from science_ipt_weights import write_csv


def data(root, mesh):
    conf = json.loads((mesh/"run.json").read_text())["settings"]
    sample = data_path()/PANEL
    paths = [sample, mesh/"reference.npz", mesh/"run.json", mesh/"controls.csv", mesh/"geometry.json"]
    paths.extend(mesh/f"L{n}.npz" for n in conf["sizes"])
    with np.load(sample, allow_pickle=False) as f:
        v, b = f["gate"], f["bias"]
        x, y = (2 <= v) & (v <= 31), abs(b) <= 36
        measured = f["didv"].T[x][:, y].astype(float)
        gate, bias = v[x], b[y]
    with np.load(paths[1], allow_pickle=False) as f:
        w, ref, drifts = f["w"], f["values"], f["drifts"]
        origins, nu = f["origins"], f["nu"]
    if (conf["model"] != CONTROL or len(nu) != 78 or not np.isfinite(measured).all()
            or not np.array_equal(gate, np.arange(2, 32)) or drifts.max() > conf["tol"]):
        raise ValueError("Incomplete reference or measurement")
    params = (root/"runs/control/params.json").read_text()
    with np.load(data_path()/"theory/ipt"/(CONTROL+".npz"), allow_pickle=False) as f:
        if str(f["params_json"]) != params:
            raise ValueError("Changed material")
    masks = {}
    for kind in ("cpu", "fp64"):
        mask = root/"replay/control"/(kind+".csv")
        paths.append(mask)
        table = {round(float(r["nu"]), 1): r["verified"] == "True" for r in read(mask)}
        masks[kind] = np.array([table[x] for x in GRID])
        if not np.array_equal(nu[origins == kind], GRID):
            raise ValueError("Need the complete original filling grid")
        for x in GRID:
            path = root/"runs/control"/kind/f"nu_{x:+.2f}.npz"
            if digest(path) != conf["inputs"][str(path)]:
                raise ArithmeticError("Different checkpoint")
            with np.load(path, allow_pickle=False) as f:
                if (not np.array_equal(f["w"], w) or str(f["params_json"]) != params
                        or float(f["T"]) != 11.6 or abs(float(f["beta"])-1/(KB*11.6)) > 5.e-15):
                    raise ArithmeticError("Inconsistent Hamiltonian, temperature or grid")
    return (w, ref, origins, nu, measured, gate, bias, masks, conf["sizes"],
            {str(path): digest(path) for path in paths})


def curves(z, blur):
    a = -np.transpose(z.imag, (2, 0, 1))/np.pi*np.array([4., 8.])[:, None, None]
    return a, fftconvolve(a, blur[None, None, :], mode="same", axes=2)


def relative(x, ref):
    return np.linalg.norm(x-ref, axis=-1)/np.linalg.norm(ref, axis=-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--mesh", type=Path, default=Path("outputs/real_mesh"))
    args = ap.parse_args()
    w, ref, origins, nu, y, gate, bias, masks, lengths, inputs = data(args.root, args.mesh)
    prepare(args.out, inputs=inputs, lengths=lengths, methods=METHODS, seed=None, T=6., rms_mV=1.,
            spectra_K=11.6, gates=gate.tolist(), bias=bias.tolist(), mixing=.1)
    rows, scores = [], []
    blur = kernel(.25)
    raw, smoothed = curves(ref, blur)
    valid = np.ones(30, dtype=bool)
    controls = {}
    for name, mask in masks.items():
        controls[name], confirmed = instrument(w, smoothed[:, origins == name], mask, gate, bias)
        valid &= confirmed
    window = abs(w) <= 36

    def process(n, method, z):
        a, b = curves(z, blur)
        record = dict(length=n, rule=method)
        for typ, local, target in (("original", a, raw), ("instrument", b, smoothed)):
            f, c = relative(local[:, :, window], target[:, :, window])
            start = local[0]+.1*local[1]
            expected = target[0]+.1*target[1]
            signal = relative(start[:, window], expected[:, window])
            for k in range(len(nu)):
                rows.append(dict(**record, kernel=typ, origin=origins[k], nu=nu[k], f=f[k], c=c[k],
                                 signal=signal[k]))
        for name in masks:
            x, _ = instrument(w, b[:, origins == name], masks[name], gate, bias)
            for tag, selected in (("all", np.ones_like(valid)), ("common", valid)):
                r, _, _ = predict(x, y, selected)
                change = np.linalg.norm((x-controls[name])[selected])/np.linalg.norm(controls[name][selected])
                scores.append(dict(**record, origin=name, group=tag, n=int(sum(selected)), relative=change, **r))

    process(0, "radial", ref)
    for n in lengths:
        with np.load(args.mesh/f"L{n}.npz", allow_pickle=False) as z:
            for key in METHODS:
                process(n, key, z[key])
    write_csv(args.out/"window.csv", rows)
    write_csv(args.out/"wong.csv", scores)
    print(len(rows), len(scores), int(sum(valid)), flush=True)


if __name__ == "__main__":
    main()
