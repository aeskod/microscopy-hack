"""Independent Wong cross-checks, a zero-weight certificate and a per-gate error floor."""
import argparse
import csv
from hashlib import md5
from io import BytesIO
from itertools import product
import json
from pathlib import Path

import numpy as np

from cascade_science.thf_reference import Model, hamiltonian, mesh
from cascade_science.tunneling import cone_fit
from science_ipt_runs import CONTROL, KB, data_path, digest, prepare
from science_ipt_weights import write_csv


# Published file checksums, https://zenodo.org/records/3653524 (Fig. 1, v1).
ZENODO = {
    "low": dict(bias="273f394e63024fa893f222d79f08ee37", gate="d47b9a878ea3eb0cdfd7e00ffca75a8b",
                didv="ded0302261c38dff4b7a6b46ddbda936"),
    "high": dict(bias="fcf679da07ae1f6db4be3f3f246f59ee", gate="36814a44ccbede98e89d79418e631497",
                 didv="09820776c30f645449ad06f873ae41c1"),
}
GRID = np.arange(39)/10
FIXED = np.array([4., .4, 0., .2, .2])
REAL = {"cpu": ("wong6stock", "cpu"), "fp64": ("wong6stock", "fp64"), "refined": ("wong6", "fp64")}
CALIBRATIONS = tuple(product((.7, .2, 1.2), (0., -1., 1.)))


def checksum(array):
    raw = BytesIO()
    np.savetxt(raw, array, fmt="%.18e", delimiter=" ", newline="\n")
    return md5(raw.getvalue(), usedforsecurity=False).hexdigest()


def panel(name, inputs):
    file = data_path()/f"experiment/wong2020/fig1c_{name}_res.npz"
    inputs[str(file)] = digest(file)
    with np.load(file) as z:
        gate, bias, y = (z[k] for k in ("gate", "bias", "didv"))
    order = slice(None, None, -1 if name == "low" else 1)
    expected = ZENODO[name]
    if checksum(gate[order]) != expected["gate"] or checksum(y[:, order]) != expected["didv"]:
        raise ValueError(f"Zenodo gate or conductance differs for {name}")
    # A correctly rounded V -> mV multiplication can have two FP64 preimages.
    # Compare the file digest for all such round trips, without changing any mV value.
    v = bias/1000.
    adjacent = np.array([np.nextafter(v, d) for d in (-np.inf, np.inf)])
    side, index = np.nonzero(adjacent*1000. == bias)
    if not np.array_equal(v*1000., bias) or len(set(index)) != len(index) or len(index) > 12:
        raise ValueError("Unexpected unit conversion")
    for choice in product((False, True), repeat=len(index)):
        volts = v.copy()
        volts[index] = np.where(choice, adjacent[side, index], v[index])
        if checksum(volts) == expected["bias"] and np.array_equal(volts*1000., bias):
            return gate, bias, y.T
    raise ValueError(f"Zenodo bias differs for {name}")


def read(path, inputs):
    inputs[str(path)] = digest(path)
    with path.open() as f:
        return list(csv.DictReader(f))


def check(actual, expected):
    np.testing.assert_allclose(actual, np.asarray(expected, float), atol=1.e-9, rtol=0., equal_nan=False)


def response(step):
    # Midpoint integration of the modulated first harmonic, independent of the FFT path.
    angle = (np.arange(160)+.5)*np.pi/160
    half = int(np.ceil((24*6*KB + np.sqrt(2))/step))
    energy = step*np.arange(-half, half+1)[:, None]-np.sqrt(2)*np.cos(angle)
    kernel = np.cosh(energy/(12*KB))**-2 @ np.sin(angle)**2
    return kernel/kernel.sum()


def channels(z, p, h, weights, use):
    """All momentum nodes, no orbit reduction, fields recomputed from the saved density."""
    dm, w = z["dm"], z["w"][use]
    vf = 2*dm[8:, 8:].trace().real-4
    vc = 2*dm[:8, :8].trace().real-8
    f = w+float(z["mu"])-p.w*vc-7*p.u*vf/8-z["sig"][use]
    c = w+float(z["mu"])-p.w*vf-p.v*vc+1j
    result = []
    for j in range(0, len(w), 128):
        d = np.column_stack([f, f, c, c, c, c])[j:j+128]
        g = np.linalg.inv(d[:, None, :, None]*np.eye(6)-h)
        a = -np.einsum("k,ukij->uij", weights, g.imag)/np.pi
        a3, a4 = a[:, 4, 4], a[:, 4, 5]
        result.append(np.column_stack([a[:, 0, 0], a[:, 2, 2], np.sqrt(2)*a[:, 0, 2], a3+a4, a3-a4]))
    return np.concatenate(result)


def maps(root, tag, engine, bias, params, inputs):
    replay = "wong6_fine" if tag == "wong6" else tag
    table = read(root/"replay"/replay/(engine+".csv"), inputs)
    check([float(r["nu"]) for r in table], GRID)
    p = Model.from_params(json.loads(params)["thf"])
    k, weights = mesh(p, 6)
    h = hamiltonian(p, k)
    step = .0625 if tag == "wong6" else .25
    blur = response(step)
    ok, curves = [], []
    for x, row in zip(GRID, table, strict=True):
        file = root/"runs"/tag/engine/f"nu_{x:+.2f}.npz"
        inputs[str(file)] = digest(file)
        with np.load(file) as z:
            if str(z["params_json"]) != params or z["terms"].tolist() != ["lmf"]:
                raise ValueError("Unexpected model")
            check([z["T"], z["gamma_c"], z["sample_len"], z["eta"]], [11.6 if tag == "control" else 6, 1, 6, .25])
            valid = bool(z["converged"]) and abs(float(z["nu"])-x) < 1.e-4
            ok.append(valid and float(row["charge_error"]) < 1.e-4 and float(row["dd"]) < .0005
                      and float(row["ds"]) < .005)
            if ok[-1] != (row["verified"] == "True"):
                raise ValueError("Replay selection changed")
            w = z["w"]
            check(w, np.arange(-300, 300+step, step))
            use = abs(w) <= 52
            a = -z["Gloc"][use].imag/np.pi
            trace = a[:, 8:].sum(axis=1)+.1*a[:, :8].sum(axis=1)
            if tag == "control":
                s = trace[:, None]
            else:
                s = channels(z, p, h, weights, use)
                check(s @ FIXED, trace)
        smooth = np.stack([np.convolve(v, blur, "same") for v in s.T])
        curves.append([np.column_stack([np.interp(bias+shift, w[use], v) for v in smooth])
                       for shift in (0., -1., 1.)])
    return np.array(curves), np.array(ok)


def sample(curves, ok, gate, cnp, shift):
    nu = (gate-cnp)/9.48
    i = np.searchsorted(GRID, nu)
    if np.any((i == 0) | (i >= len(GRID))):
        raise ValueError("Filling extrapolation")
    part = ((nu-GRID[i-1])/(GRID[i]-GRID[i-1]))[:, None, None]
    x = curves[:, (0., -1., 1.).index(shift)]
    return x[i-1]+part*(x[i]-x[i-1]), ok[i] & ok[i-1]


def folds(mask):
    # Use distances in the original 30-gate grid even when rejected gates are absent.
    for j in range(5):
        train = mask.copy()
        train[max(0, 6*j-1):6*j+7] = False
        test = np.flatnonzero(mask & (np.arange(len(mask))//6 == j))
        if len(test):
            yield j, train, test


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def fixed_score(x, y, mask):
    pred, baseline = np.zeros_like(y), np.zeros_like(y)
    for _, train, test in folds(mask):
        u, v = x[train], y[train]
        slope = np.linalg.lstsq((u-u.mean()).reshape(-1, 1), (v-v.mean()).ravel(), rcond=None)[0][0]
        pred[test] = v.mean()+max(slope, 0.)*(x[test]-u.mean())
        baseline[test] = v.mean(axis=0)
    return [rms((a-y)[mask]) for a in (pred, baseline)]


def min_eigenvalue(w):
    a, b, c, d, e = w
    return min((a+b-np.hypot(a-b, np.sqrt(2)*c))/2, d, e)


def coherent_score(x, y, mask, profile, saved=None):
    """Check feasibility, dual feasibility and complementarity independently of the solver."""
    pred, baseline = np.zeros_like(y), np.zeros_like(y)
    worst = 0.
    axis = 0 if profile else tuple(range(y.ndim))
    for j, train, test in folds(mask):
        if saved is None:
            weight = cone_fit(x[train], y[train], profile=profile).weights
        else:
            row, = [r for r in saved if int(r["block"]) == j]
            weight = np.array([float(row[f"w{i}"]) for i in range(5)])
        x0, y0 = x[train].mean(axis=axis), y[train].mean(axis=axis)
        pred[test] = y0+(x[test]-x0) @ weight
        baseline[test] = y[train].mean(axis=0)
        u, v = (x[train]-x0).reshape(-1, 5), (y[train]-y0).ravel()
        scale, norm = np.linalg.norm(u, 2), np.linalg.norm(v)
        gradient = u.T @ (u @ weight-v)/(scale*norm)
        w = weight*scale/norm
        error = max(-min_eigenvalue(w), -min_eigenvalue(gradient), abs(w @ gradient))
        if not np.isfinite(error) or error > 1.e-8:
            raise ArithmeticError(f"Invalid channel weights, residual {error}")
        worst = max(worst, error)
    return rms((pred-y)[mask]), rms((baseline-y)[mask]), worst


def profile_bound(x, y):
    """Largest pairing with a trace-one positive weight, after removing the bias profile."""
    u, v = x-x.mean(axis=0), y-y.mean(axis=0)
    a, b, c, d, e = (u*v[..., None]).mean(axis=(0, 1))
    return max((a+b+np.hypot(a-b, np.sqrt(2)*c))/2, d, e)


def floor(x, y):
    # Give every gate its own signed weights and intercept, fitted to that same observation.
    u, v = x-x.mean(axis=1, keepdims=True), y-y.mean(axis=1, keepdims=True)
    left, singular, _ = np.linalg.svd(u, full_matrices=False)
    if (singular[:, -1] <= 1.e-10*singular[:, 0]).any():
        raise ArithmeticError("Rank of the channel span is uncertain")
    projection = (left @ (left.transpose(0, 2, 1) @ v[..., None]))[..., 0]
    residual = v-projection
    return dict(floor_nS=rms(residual), fraction=(rms(residual)/rms(v))**2,
                condition_max=(singular[:, 0]/singular[:, -1]).max())


def interpolate(panel_data, gates, biases):
    gate, bias, y = panel_data
    if gates.min() < gate[0] or gates.max() > gate[-1] or biases.min() < bias[0] or biases.max() > bias[-1]:
        raise ValueError("Experimental extrapolation")
    slices = np.array([np.interp(gates, gate, row) for row in y.T])
    return np.array([np.interp(biases, bias, row) for row in slices.T])


def symmetry(low, high, gate, calibration):
    for cnp, shift in CALIBRATIONS:
        v = np.arange(-35, 36)
        pos = interpolate(low, gate, v+shift)
        neg = interpolate(low, 2*cnp-gate, -v+shift)
        other = interpolate(high, 2*cnp-gate, -v+shift)
        for name, a, b in (("mirror_low", pos, neg), ("mirror_high", pos, other),
                           ("repeat", neg, other), ("unmirrored", pos, neg[:, ::-1])):
            row, = [r for r in calibration if float(r["cnp"]) == cnp and float(r["shift"]) == shift
                    and r["comparison"] == name and r["group"] == "all"]
            corr = np.array([np.corrcoef(u, v)[0, 1] for u, v in zip(a, b, strict=True)])
            check([corr.mean(), np.median(corr), (corr < 0).sum(), np.sqrt(np.mean(2-np.sqrt(2+2*corr)))],
                  [row[k] for k in ("mean_r", "median_r", "negative", "lower")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    root, inputs = args.root, {}
    low, high = (panel(k, inputs) for k in ("low", "high"))
    gate = np.arange(2., 32.)
    bias = low[1][abs(low[1]) <= 36]
    y = low[2][np.isin(low[0], gate)][:, abs(low[1]) <= 36]
    if y.shape != (30, 90) or not np.isfinite(y).all():
        raise ValueError("Unexpected observation window")
    symmetry(low, high, gate, read(root/"channelscore/calibration.csv", inputs))
    file = data_path()/"theory/ipt"/(CONTROL+".npz")
    inputs[str(file)] = digest(file)
    with np.load(file) as z:
        params = str(z["params_json"])
    file = root/"channels/signals.npz"
    inputs[str(file)] = digest(file)
    with np.load(file) as z:
        signals = {key: z[key] for key in z.files}
    check(signals["gate"], gate)
    check(signals["bias"], bias)
    index = np.searchsorted(signals["energy"], bias)
    check(signals["energy"][index], bias)
    scores = read(root/"channelscore/scores.csv", inputs)
    weights = read(root/"channelscore/folds.csv", inputs)
    stm = read(root/"stm/stm.csv", inputs)
    stm6 = read(root/"stm6/scores.csv", inputs)
    all_gates = np.ones(len(gate), bool)
    curves = {}
    for engine in ("cpu", "fp64"):
        x, _ = sample(*maps(root, "control", engine, bias, params, inputs), gate, .7, 0.)
        row, = [r for r in stm if r["model"] == engine and r["trial"] == "nominal" and r["sample"] == "all"]
        check(fixed_score(x[..., 0], y, all_gates), [row["absolute"], row["profile"]])
    for name, (tag, engine) in REAL.items():
        series = maps(root, tag, engine, bias, params, inputs)
        curves[name] = {pair: sample(*series, gate, *pair) for pair in CALIBRATIONS}
        x, use = curves[name][.7, 0.]
        check(x, signals["curve_"+name][:, index])
        check(use, signals["ok_"+name])
        row, = [r for r in stm6 if r["model"] == tag+"/"+engine and r["trial"] == "nominal"
                and r["group"] == "unfiltered"]
        check(fixed_score(x @ FIXED, y, all_gates), [row["absolute"], row["profile"]])
        print(name, "max channel difference", abs(x-signals["curve_"+name][:, index]).max(), flush=True)
    paired = np.logical_and.reduce([v[.7, 0.][1] for v in curves.values()])
    check(paired, signals["ok_cpu"] & signals["ok_fp64"] & signals["ok_ct_primary"])
    stable = np.logical_and.reduce([mask for v in curves.values() for _, mask in v.values()])
    target = y @ signals["weights"]
    verified = {}
    for row in scores:
        if row["subset"] not in ("paired", "all"):
            continue
        mask = paired if row["subset"] == "paired" else all_gates
        if row["signal"] == "curve":
            x, obs = curves[row["series"]][.7, 0.][0], y
        else:
            x, obs = signals["zero_"+row["series"]], target
        profile = row["profile"] == "True"
        if row["mode"] == "fixed" and not profile:
            check(fixed_score(x @ FIXED, obs, mask), [row["rmse"], row["baseline"]])
        if row["mode"] == "coherent":
            keys = ("signal", "series", "subset", "profile", "mode")
            saved = [r for r in weights if all(r[k] == row[k] for k in keys)]
            trial = coherent_score(x, obs, mask, profile, saved)
            check(trial[:2], [row["rmse"], row["baseline"]])
            verified[row["signal"], row["series"], row["subset"], profile] = trial
    print("Max normalized residual for saved weights", max(r[2] for r in verified.values()))
    results = []
    for key, selection in (("all", all_gates), ("paired", paired), ("stable", stable)):
        for name, series in curves.items():
            for (cnp, shift), (x, _) in series.items():
                if key != "stable" and (cnp, shift) != (.7, 0.):
                    continue
                train = [profile_bound(x[t], y[t]) for _, t, _ in folds(selection)]
                full = profile_bound(x[selection], y[selection])
                if key == "stable":
                    absolute, adjusted = (coherent_score(x, y, selection, flag) for flag in (False, True))
                else:
                    absolute, adjusted = (verified["curve", name, key, flag] for flag in (False, True))
                if max(full, *train) < 0 and key != "stable":
                    row, = [r for r in scores if r["signal"] == "curve" and r["series"] == name
                            and r["mode"] == "coherent" and r["profile"] == "True" and r["subset"] == key]
                    check([float(row["rmse"]), float(row["fit_ratio"])], [row["baseline"], 1.])
                ref = curves["cpu"][cnp, shift][0][selection] @ FIXED
                results.append(dict(group=key, series=name, cnp=cnp, shift=shift, n=int(selection.sum()),
                                    full_max=full, train_max=max(train), folds=len(train),
                                    negative_folds=sum(v < 0 for v in train),
                                    coherent=absolute[0], adjusted=adjusted[0], baseline=adjusted[1],
                                    residual=max(absolute[2], adjusted[2]),
                                    relative_to_cpu=rms(x[selection] @ FIXED-ref)/rms(ref),
                                    **floor(x[selection], y[selection])))
    prepare(args.out, inputs=inputs, zenodo=ZENODO, calibrations=CALIBRATIONS, paired=gate[paired].tolist(),
            stable=gate[stable].tolist(), seed=None)
    write_csv(args.out/"audit.csv", results)
    print("Saved", len(results), "rows to", args.out)


if __name__ == "__main__":
    main()
