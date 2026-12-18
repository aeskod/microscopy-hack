"""Compare broad even and odd STM responses without analytic continuation."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from cascade_science.band_independent import blocked, fwhm, make_band, match
from cascade_science.thermal_filter import design as zero_design, instrument
from cascade_science.thf_reference import Problem
from cascade_science.tunneling import fixed
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_runs import CONTROL, KB, data_path, digest, json_dump, prepare
from science_ipt_stm import PANEL

TEMPERATURE = 6.
RMS = 1.
BETA = 1/(KB*TEMPERATURE)
OMEGA = np.pi*(2*np.arange(12)+1)/BETA
SEED = 14062
BACKGROUND = .01
SCALES = ("inner", "middle", "outer")


def designs(bias, family):
    x = np.r_[np.arange(-80., 80.001, .075), np.arange(-128., -80.), np.arange(81., 129.)]
    response = instrument(x[:, None]-bias, BETA, RMS)
    result, cert, poles, candidates = {}, {}, {}, {}

    def design(indices, side, floor=0.):
        trial = match(make_band(OMEGA[indices], side, floor), bias, BETA, RMS, response=response, x=x)
        status = trial.certificate()
        if side:
            status["accepted"] &= bool(6 <= abs(status["peak_at"]) <= 20)
        even, odd = trial.band.coefficients
        status.update(omega=OMEGA[indices].tolist(), weights=trial.weights.tolist(),
                      real_negative=odd.tolist(), imag_negative=even.tolist(), floor=floor,
                      first_moment=float(trial.observed(bias)))
        return trial, status

    poles["center"] = np.arange(2)+(family == "smooth")
    result["center"], cert["center"] = design(poles["center"], 0)
    smooth = ((1, 2, 3, 5, 9), (2, 3, 4, 6, 10), (3, 4, 5, 7, 11))
    for k, scale in enumerate(SCALES):
        indices = np.array(smooth[k]) if family == "smooth" else np.arange(1+2*k, 5+2*k)
        floors = (.25, .5, 1.) if family == "smooth" else (0.,)
        pairs = [(design(indices, -1, floor), design(indices, 1, floor)) for floor in floors]
        best = min(pairs, key=lambda v: (not all(a[1]["accepted"] for a in v),
                                         max(a[1]["bound"] for a in v)))
        candidates[scale] = [[{k: v for k, v in item.items() if k != "weights"} for _, item in pair]
                             for pair in pairs]
        for end, (trial, status) in zip(("left", "right"), best, strict=True):
            name = f"{scale}_{end}"
            result[name], cert[name], poles[name] = trial, status, indices
    return result, cert, poles, candidates


def contrast(specs, key):
    scale, kind = key.split("_")
    left, right = specs[scale+"_left"], specs[scale+"_right"]
    if kind == "odd":
        return right-left
    return specs["center"]-(right+left)/2


def contrasts():
    return [f"{scale}_{kind}" for scale in SCALES for kind in ("odd", "center")]


def contrast_errors(cert, name):
    scale, kind = name.split("_")
    a, b = (cert[f"{scale}_{s}"] for s in ("left", "right"))
    c = cert["center"]
    if kind == "odd":
        return a["bound"]+b["bound"], a["accepted"] and b["accepted"]
    return c["bound"]+(a["bound"]+b["bound"])/2, c["accepted"] and a["accepted"] and b["accepted"]


def synthetic(design, cert, poles):
    atom = np.array([-120., -60., -36., -19., -14., -8., 0., 8., 14., 19., 36., 60., 120.])
    base = 1/(1j*OMEGA-atom[:, None])
    rng = np.random.default_rng(SEED)
    noisy = base[8][None, :]+3.e-5*(rng.standard_normal((10000, len(OMEGA)))+
                                    1j*rng.standard_normal((10000, len(OMEGA))))
    exact, scores = {}, {}
    for k, m in design.items():
        g = m.band.imaginary_axis(base[:, poles[k]])
        spectrum = m.band.kernel(atom)
        measured = m.observed(instrument(atom[:, None]-m.bias, BETA, RMS))
        ferr = np.absolute(g-spectrum).max()
        merr = np.absolute(measured-spectrum).max()
        if ferr > 1.e-11 or merr > cert[k]["bound"]:
            raise ArithmeticError("Atom projection violates its bound")
        exact[k] = g
        scores[k] = dict(atom=atom.tolist(), measured=measured.tolist(), exact=g.tolist(),
                         projection_error=ferr, instrument_error=merr)
    for k in contrasts():
        kernel = contrast(exact, k)
        simulated = contrast({label: m.band.imaginary_axis(noisy[:, poles[label]])
                              for label, m in design.items()}, k)
        lo, hi = np.quantile(simulated, [.025, .975])
        if k.endswith("odd") and (abs(kernel[6]) > 1.e-11 or np.max(abs(kernel+kernel[::-1])) > 1.e-11
                                  or np.any(kernel[7:10] <= 0)):
            raise ArithmeticError("Odd band sign or mirror control failed")
        if k.endswith("center") and np.any(kernel[6] <= kernel[7:10]):
            raise ArithmeticError("The center contrast fails center-to-wing redistribution")
        scores[k] = dict(atom=atom.tolist(), target=kernel.tolist(), noisy_atom=14., input_noise=3.e-5,
                         noise_sd=float(simulated.std(ddof=1)), q025=float(lo), q975=float(hi))
    return scores


def ct(root, targets, inputs):
    chosen = {}
    for folder, series in (("ctcheck_gates", "gates"), ("ct_retry_gates", "gates_retry")):
        path = root/folder/"checks.csv"
        inputs[str(path)] = digest(path)
        for row in read(path):
            filling = float(row["nu"])
            if (row["series"] != series or row["input_archived"] != "True" or int(row["heldout"]) != 6
                    or filling not in targets or (series == "gates" and filling in chosen)
                    or (series == "gates_retry" and (filling not in chosen or chosen[filling][1]))):
                raise ValueError(f"Unexpected CT series at {filling}")
            valid = row["verified"] == "True"
            if series == "gates" or valid:
                chosen[filling] = path.parent/f"{series}_{filling:+.4f}.npz", valid
    raw, gf, gc, valid, sources = [], [], [], [], []
    for filling in targets:
        path, good = chosen[filling]
        inputs[str(path)] = digest(path)
        with np.load(path) as data:
            if (data["green"].shape[0] != 6 or data["green"].shape[1] < len(OMEGA)
                    or not np.allclose(data["z"][:len(OMEGA)], 1j*OMEGA, atol=1.e-12, rtol=0.)):
                raise ValueError("CT temperature or samples changed")
            raw.append(data["green"][:, :len(OMEGA)])
            gf.append(data["gf"][:len(OMEGA)])
            gc.append(data["gc"][:len(OMEGA)])
        valid.append(good)
        sources.append(str(path))
    return np.array(raw), np.array(gf), np.array(gc), np.array(valid), sources


def axis(folder, targets, qmc, inputs):
    config = folder/"run.json"
    table = folder/"axis.csv"
    inputs.update({str(path): digest(path) for path in (config, table)})
    cfg = json.loads(config.read_text())["settings"]
    p, lat, hashes = configuration(cfg["model"], cfg["length"], qmc)
    if hashes != cfg["source_sha256"] or cfg["model"] != CONTROL or abs(cfg["beta"]/BETA-1) > 1.e-12:
        raise ValueError("Wrong imaginary-axis parameters")
    problem = Problem(p, lat, cfg["beta"], cfg["size"], cfg["gamma"], cfg["convention"])
    rows = {float(r["nu"]): r for r in read(table)}
    f, c = [], []
    for nu in targets:
        row = rows[nu]
        path = folder/f"nu_{nu:+.4f}.npz"
        inputs[str(path)] = digest(path)
        with np.load(path) as data:
            z = data["z"][:len(OMEGA)]
            if (row["converged"] != "True" or not np.allclose(z, 1j*OMEGA, atol=1.e-12, rtol=0.)
                    or not np.array_equal(problem.grid.z, data["z"])):
                raise ValueError("IPT state or temperature changed")
            zf = z+float(row["mu_f"])-7*p.u*float(data["vf"])/8-data["sigma"][:len(OMEGA)]
            zc = z+float(row["mu_c"])+1j*cfg["gamma"]
            gf, gc = lat.green(zf, zc)
        if abs(gf[0]-complex(float(row["gf0_re"]), float(row["gf0_im"]))) > 1.e-10:
            raise ArithmeticError("IPT first frequency differs from the saved state")
        f.append(gf)
        c.append(gc)
    return np.array(f), np.array(c)


def evaluate(shapes, poles, green, key):
    return contrast({k: item.band.imaginary_axis(green[..., poles[k]])
                     for k, item in shapes.items()}, key)


def check_existing_channels(root, gate, bias, didv, branches, ct_lattice, valid, inputs):
    """Check channels and gate calibration against the archived even observable."""
    measured_bias = abs(bias) <= 36.
    response = zero_design(bias[measured_bias], BETA, RMS, height=.13)
    errors = {}
    path = root/"channels/signals.npz"
    inputs[str(path)] = digest(path)
    with np.load(path) as prior:
        if (not np.array_equal(prior["gate"], gate) or not np.array_equal(prior["bias"], bias[measured_bias])
                or not np.array_equal(prior["ok_ct_retry"], valid)):
            raise ValueError("Archived channels used different comparable points")
        for key, (gf, gc) in (("gates", branches["ipt_forward"]), ("gates_back", branches["ipt_backward"]),
                              ("ct_retry", ct_lattice)):
            current = response.imaginary(4*gf+.8*gc)
            errors[key] = float(np.max(abs(current-prior["zero_"+key] @ fixed())))
        errors["weights"] = float(np.max(abs(prior["weights"]-response.weights)))
    path = root/"channelscore/heldout.npz"
    inputs[str(path)] = digest(path)
    with np.load(path) as prior:
        if not np.array_equal(prior["gate"], gate):
            raise ValueError("Archived scores used a different gate grid")
        errors["measured"] = float(np.max(abs(didv[:, measured_bias] @ response.weights-prior["target"])))
    if max(errors.values()) > 1.e-9:
        raise ArithmeticError(f"Current channel conventions differ from the archived comparison: {errors}")
    return errors


def confident(model, sampling, valid, systematic, critical):
    """Flag opposite signs for both IPT and both CT descriptions under shared bounds."""
    out = {}
    for name, series in (("level", model), ("adjacent", {k: np.diff(v) for k, v in model.items()})):
        delta = name == "adjacent"
        good = valid[:-1] & valid[1:] if delta else valid.copy()
        se = sampling[:-1]+sampling[1:] if delta else sampling
        sys = systematic*(2 if delta else 1)
        signs = {}
        for k, value in series.items():
            err = sys+critical*se if k.startswith("ct") else sys
            signs[k] = np.where(abs(value) > err, np.sign(value), 0).astype(int)
        opposite = ((signs["ipt_forward"] == signs["ipt_backward"])
                    & (signs["ct_direct"] == signs["ct_lattice"])
                    & (signs["ipt_forward"]*signs["ct_direct"] == -1) & good)
        out[name] = dict(opposite=np.flatnonzero(opposite).tolist(),
                         signs={k: v.tolist() for k, v in signs.items()})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--design-only", action="store_true")
    parser.add_argument("--family", choices=("original", "smooth"), default="smooth")
    args = parser.parse_args()
    source = data_path()/PANEL
    with np.load(source) as data:
        bias = data["bias"]
        ib = abs(bias) <= 60.
        bias = bias[ib]
    shapes, certificates, poles, candidates = designs(bias, args.family)
    synthetic_results = synthetic(shapes, certificates, poles)
    design_info = dict(certificates=certificates, candidates=candidates, synthetic=synthetic_results,
                       fwhm=fwhm(BETA, RMS), bias=bias.tolist(), family=args.family)
    inputs = {PANEL: digest(source)}
    if args.design_only:
        prepare(args.out, inputs=inputs, seed=SEED, design_only=True)
        json_dump(args.out/"design.json", design_info)
        return

    with np.load(source) as data:
        gate = data["gate"]
        ig = (gate >= 2) & (gate <= 31)
        gate = gate[ig]
        didv = data["didv"].T[ig][:, ib].astype(float)
    if not (np.array_equal(gate, np.arange(2, 32)) and np.isfinite(didv).all()):
        raise ValueError("Unexpected experimental gate or dI/dV")
    nu = np.round((gate-.7)/9.48, 4)
    raw, gf_ct, gc_ct, valid, sources = ct(args.root, nu, inputs)
    branches = {name: axis(args.root/"axis2"/folder, nu, args.root/"qmc", inputs)
                for name, folder in (("ipt_forward", "gates"), ("ipt_backward", "gates_back"))}
    archive_check = check_existing_channels(args.root, gate, bias, didv, branches, (gf_ct, gc_ct), valid, inputs)

    midslope = (abs(bias) >= 40.) & (abs(bias) <= 55.)
    p = np.stack((np.ones_like(bias), bias), axis=1)
    backgrounds = (p @ np.linalg.lstsq(p[midslope], didv[:, midslope].T, rcond=None)[0]).T
    critical = float(t.ppf(1-.05/(2*2*len(contrasts())*(2*len(gate)-1)), df=5))
    results = {}
    for k in contrasts():
        model_bound, accepted = contrast_errors(certificates, k)
        weights = contrast({name: m.weights for name, m in shapes.items()}, k)
        raw_y = didv @ weights
        detrended = (didv-backgrounds) @ weights
        slope_scale = float(weights @ bias)
        entry = dict(accepted=accepted, error_per_mass=model_bound, slope_scale=slope_scale,
                     bias_noise_l2=float(np.linalg.norm(weights)), bias_noise_l1=float(np.abs(weights).sum()),
                     slope_sensitive=int((abs(raw_y) <= abs(slope_scale)*BACKGROUND).sum()),
                     wing_background_changes_sign=int((raw_y*detrended < 0).sum()),
                     measured=raw_y.tolist(), wing_residual=detrended.tolist(), variants={})
        for mix in (.1, 0.):
            models = {name: evaluate(shapes, poles, 4*gf+8*mix*gc, k) for name, (gf, gc) in branches.items()}
            shots = evaluate(shapes, poles, 4*raw+8*mix*gc_ct[:, None, :], k)
            models["ct_direct"] = shots.mean(axis=1)
            models["ct_lattice"] = evaluate(shapes, poles, 4*gf_ct+8*mix*gc_ct, k)
            se = shots.std(axis=1, ddof=1)/np.sqrt(shots.shape[1])
            bounds = (4+8*mix)*model_bound
            signs = confident(models, se, valid, bounds, critical)
            items = {}
            for target, y in (("raw", raw_y), ("wing_residual", detrended)):
                metrics, pred = blocked(gate, y, models, valid)
                for name in ("ct_direct", "ct_lattice"):
                    m = metrics[name]
                    ipt = [metrics[tag] for tag in ("ipt_forward", "ipt_backward")]
                    win = all(m["rmse"] < another["rmse"] for model, another in metrics.items()
                              if not model.startswith("ct"))
                    wins = sum(all(test["rmse"] < other["blocks"][j]["rmse"] for other in ipt)
                               for j, test in enumerate(m["blocks"]))
                    dwin = all(m["delta_rmse"] < another["delta_rmse"] for model, another in metrics.items()
                               if not model.startswith("ct"))
                    m.update(block_wins_over_ipt=wins, robust_gain=bool(win and wins >= 4 and dwin and accepted))
                items[target] = dict(metrics=metrics, predicted={name: [float(v) if good else None
                                                                       for v, good in zip(val, valid, strict=True)]
                                                               for name, val in pred.items()})
            entry["variants"][str(mix)] = dict(scores=items, signs=signs, mismatch_model_bound=bounds,
                                               ct_direct_se=se.tolist(),
                                               model={name: val.tolist() for name, val in models.items()})
        results[k] = entry

    prepare(args.out, inputs=inputs, gates=gate.tolist(), source_ct=sources, seed=SEED,
            temperature=TEMPERATURE, modulation_rms=RMS, gate_holdout=5, guard=1)
    json_dump(args.out/"design.json", design_info)
    json_dump(args.out/"comparison.json", dict(gate=gate.tolist(), filling=nu.tolist(), valid=valid.tolist(),
                                              critical=critical, contrasts=results, archive_check=archive_check))


if __name__ == "__main__":
    main()
