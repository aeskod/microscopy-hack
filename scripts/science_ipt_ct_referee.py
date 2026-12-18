"""Audit archived A states without rerunning the CT-HYB iteration."""
import argparse
import csv
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import expit, softmax


MODEL = "th1.02_xi10_eps6"
BETA = 1 / (0.08617333262 * 11.6)
PROJECTIONS = (
    ("third_ct", 512, 32),
    ("third_deep", 1024, 48),
)


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def se(x, axis=0):
    return np.std(x, axis=axis, ddof=1) / np.sqrt(x.shape[axis])


def center(green):
    # 8 direct terms and the first 16 terms of Euler's geometric expansion.
    direct, tail = 8, 16
    probability = np.cumsum([comb(tail, n) for n in range(tail, 0, -1)])[::-1]
    # Weight j is P(Binomial(16, 1/2) > j).
    weights = np.ones(direct + tail)
    weights[direct:] = probability / 2**tail
    weights *= (-1.)**np.arange(direct + tail)
    return (-2 / np.pi) * green[..., :len(weights)].imag @ weights


def table_delta(bath, z, beta):
    """Analytic integral of each linear segment, computed without an FFT."""
    width = beta / (len(bath) - 1)
    phase = np.exp(z[:, None] * (width * np.arange(len(bath) - 1)))
    ew = np.expm1(z * width)
    return (bath[0] + bath[-1] + ew * (phase @ (np.diff(bath) / width)) / z) / z


def moment(n, pair, u):
    # Variance of the sum of the other seven occupations.
    return 7 * u*u * ((n - n*n) + 6 * (pair - n*n))


def lower_pair(n):
    charge = 8*n
    integer = np.floor(charge)
    return (integer * (integer - 1) + 2 * integer * (charge - integer)) / 56


def spectral_extrema(green, first, second, n, beta, enforce_moments=True):
    """Find positive pole witnesses inside the rectangular 3-SE data region.

    These extrema refer only to the sampled pole grid. This test can exhibit a
    counterexample, but the grid is not a bound over continuous spectra.
    """
    energy = np.unique(np.r_[np.linspace(-180, 180, 1801), -np.geomspace(180, 2000, 128),
                             np.geomspace(180, 2000, 128)])
    z = 1j*np.pi/beta * (1 + 2*np.arange(green.shape[-1]))
    kernels = 1 / (z[:, None] - energy)
    m = green.mean(axis=0)
    errors = np.r_[se(green.real), se(green.imag)]
    inputs = np.r_[kernels.real, kernels.imag]
    obs = np.r_[m.real, m.imag]
    inequalities = np.vstack((inputs/errors[:, None], -inputs/errors[:, None]))
    limits = np.r_[obs, -obs] / np.tile(errors, 2)
    scale = np.sqrt(second)
    eq = np.vstack((np.ones_like(energy), energy/scale, (energy/scale)**2,
                    expit(-beta*energy)))
    eq_targets = [1, first/scale, 1, n]
    if not enforce_moments:
        eq, eq_targets = eq[[0, 3]], [1, n]
    # Use the stable, even expression for the thermal midpoint kernel.
    factor = np.exp(-beta*np.abs(energy)/2)
    central = beta/np.pi * factor/(1 + factor**2)
    # Find the smallest residual before attaching a bounded error box.
    slack_column = -np.ones(len(limits))
    feasibility = linprog(np.r_[np.zeros(len(energy)), 1.],
                          A_ub=np.column_stack((inequalities, slack_column)), b_ub=limits,
                          A_eq=np.column_stack((eq, np.zeros(len(eq)))), b_eq=eq_targets,
                          method="highs-ds")
    if not feasibility.success:
        raise ArithmeticError(f"Could not construct a positive spectral control: {feasibility.message}")
    budget = max(3., feasibility.fun+.01)
    out = []
    for sign in (1, -1):
        solve = linprog(sign*central, A_ub=inequalities, b_ub=limits+budget,
                        A_eq=eq, b_eq=eq_targets, method="highs-ds")
        if not solve.success:
            raise ArithmeticError(f"Spectral extremum failed: {solve.message}")
        residual = np.max(abs(inputs@solve.x-obs)/errors)
        if residual > budget + 1.e-6 or np.max(abs(eq@solve.x-eq_targets)) > 1.e-7:
            raise ArithmeticError("Spectral extremum failed the constraints")
        out.append(dict(value=sign*solve.fun, max_residual=residual,
                        poles=[[float(e), float(w)] for e, w in zip(energy, solve.x, strict=True)
                               if w > 1.e-10]))
    return dict(minimum_budget=feasibility.fun, budget=budget, extrema=out)


def atomic_control(beta, u, mu):
    charge = np.arange(9)
    prob = softmax(np.log([comb(8, int(m)) for m in charge])
                   - beta * (u/2 * (charge - 4)**2 - mu * (charge - 4)))
    energy = u * (charge[:-1] - 3.5) - mu
    poles = ((8-charge[:-1])*prob[:-1] + charge[1:]*prob[1:])/8
    n = charge @ prob / 8
    d = (charge*(charge-1)) @ prob / 56
    factor = np.exp(-beta*abs(energy)/2)
    exact = beta/np.pi * poles @ (factor/(1+factor**2))
    green = (1 / ((1j*np.pi/beta * (1 + 2*np.arange(32)))[:, None]-energy)) @ poles
    first, second = poles @ energy, poles @ energy**2
    score = dict(n=n, pair=d, S=exact, S_error=abs(exact-center(green)), mass=poles.sum(),
                 first_moment_error=first-(7*u*(n-.5)-mu),
                 second_moment_error=second-(first*first+moment(n, d, u)))
    if (abs(score["mass"]-1) > 1.e-14 or score["S_error"] > 2.e-13
            or abs(score["first_moment_error"]) > 1.e-9 or abs(score["second_moment_error"]) > 1.e-8):
        raise ArithmeticError("Atomic spectral identities differ")
    return score


def instrument_counterexample(beta):
    energy = np.array([0., 2., 4., 7.])
    factor = np.exp(-beta*energy/2)
    central = beta/np.pi * factor/(1+factor**2)
    a = np.vstack((np.ones_like(energy), energy**2, central))
    _, _, v = np.linalg.svd(a)
    weights = v[-1]
    # Each absolute energy includes symmetric contributions at +/- energy.
    # Both measures have mass 1, n=1/2, first moment zero, and the same M2 and S.
    weights = np.vstack((np.maximum(weights, 0), np.maximum(-weights, 0)))
    weights /= weights.sum(axis=1, keepdims=True)
    j = np.arange(1, 97)
    angles = np.pi*j/97
    result = {}
    for rms in (0., 1.):
        f = expit(-beta*(energy[:, None]-np.sqrt(2)*rms*np.cos(angles)))
        kernel = (f*(1-f)) @ (2*beta*np.sin(angles)**2/97)
        result[str(rms)] = (weights @ kernel).tolist()
    return dict(energy=energy.tolist(), weights=weights.tolist(), S=(weights@central).tolist(),
                second=(weights@energy**2).tolist(), instrument=result)


def folder_data(folder, root, size, frequencies, inputs):
    def include(path):
        inputs[str(path)] = hash_file(path)
        return path

    meta = json.loads(include(folder/"run.json").read_text())["settings"]
    config = meta["settings"]
    nu, beta, gamma = meta["nu"], config["beta"], config["gamma"]
    if (config["model"], config["length"], gamma, config["size"], meta["frequencies"],
            meta["enforce"], config["convention"]) != (MODEL, 6, 1., size, frequencies, True, "bare"):
        raise ValueError(f"Unexpected model or discretization: {folder}")
    if meta["restart"] or not np.isclose(beta, BETA, rtol=2.e-9, atol=0):
        raise ValueError(f"Unexpected beta: {beta}")
    axis = root.parent / meta["axis"]
    start = axis / f"nu_{nu:+.4f}.npz"
    include(start)
    include(axis/"run.json")
    if inputs[str(start)] != meta["axis_hash"]:
        raise ValueError(f"Wrong IPT start: {folder}")
    rows = table(include(folder/"steps.csv"))
    held = [r for r in rows if r["held_out"] == "True"]
    if len(held) != meta["verify"] or len(rows) != meta["steps"] + meta["verify"]:
        raise ValueError(f"Incomplete CT trajectory: {folder}")
    with np.load(include(folder/"frozen.npz"), allow_pickle=False) as f:
        frozen = {key: f[key] for key in ("delta", "bath", "mu_c", "mu_f")}
    samples, greens, deltas, dg = [], [], [], []
    for r in held:
        with np.load(include(folder/f"step_{int(r['step']):03d}.npz"), allow_pickle=False) as z:
            if float(z["nu"]) != nu or not all(np.array_equal(z[k+"_in"], v) for k, v in frozen.items()):
                raise ValueError(f"Held-out measurements changed their input: {folder}")
            samples.append(z["samples"])
            greens.append(z["green"])
            deltas.append(z["delta_out"] - frozen["delta"])
            dg.append(z["dg"])
    samples, greens = np.asarray(samples), np.asarray(greens)
    c, f = float(frozen["mu_c"]), float(frozen["mu_f"])
    u, w, v = [config["parameters"][key] for key in ("u", "w", "v")]
    n, d, k = samples.mean(axis=(0, 1, 2))
    vf, vc = 8*n-4, nu-(8*n-4)
    f_level = f-7*u*(n-.5)
    a = frozen["bath"][0]+frozen["bath"][-1]
    mass = moment(n, d, u)
    z = 1j*np.pi/beta * (1+2*np.arange(frequencies))
    measured = greens.mean(axis=(1, 2))
    block_mid = center(greens)
    mid, chain = block_mid.mean(axis=(1, 2)), block_mid.mean(axis=2).ravel()
    split = block_mid.shape[2]//2
    block_gap = (block_mid[:, :, split:].mean(axis=2)-block_mid[:, :, :split].mean(axis=2)).ravel()
    start_gap = block_mid[:, -2:, :].mean(axis=(1, 2))-block_mid[:, :2, :].mean(axis=(1, 2))
    corrections = np.array([[float(h["df"]), float(h["dc"])] for h in held])
    checks = dict(charge=np.mean([float(h["dcharge"]) for h in held]),
                  Hartree=c+w*vf+v*vc-w*vc-f,
                  bath=float(np.max(abs(np.mean(deltas, axis=0)))),
                  green=float(np.max(abs(np.mean(dg, axis=0)))),
                  projection_n=np.mean([float(h["dnf_proj"]) for h in held]))
    levels = list(reversed([float(r["mu_c"]) for r in rows if r["held_out"] != "True"]))
    out = dict(mu=c+w*vf+v*vc, mu_c=c, mu_f=f, f_level=f_level, S=mid.mean(),
               minus_im=-measured[:, 0].imag.mean(),
               S_se_steps=se(mid), S_se_chains=se(chain),
               split_difference=block_gap.mean(), split_se=se(block_gap),
               start_difference=start_gap.mean(), start_se=se(start_gap),
               S_steps=mid.tolist(), n=n, pair=d, margin=d-lower_pair(n),
               n_se=se(samples[..., 0].mean(axis=(1, 2))), order=k,
               delta_mass=a, sigma_mass=mass, moment1=-f_level, moment2=f_level**2+a+mass,
               seed=meta["seed"], nsteps=len(held), chains=greens.shape[1],
               Hamiltonian=config["source_sha256"], correction=corrections.mean(axis=0).tolist(),
               correction_se=se(corrections).tolist(),
               tail_mu_c_range=np.ptp(levels[:meta["average"]]),
               tail_mu_c_halves=[np.mean(half) for half in np.array_split(levels[:meta["average"]], 2)],
               time_delta_err=float(abs(table_delta(frozen["bath"], z, beta)-frozen["delta"][:len(z)]).max()),
               residual=checks, passed=all(abs(value)<limit for value, limit in
                                           zip(checks.values(), (.015, .5, .075, .005, .003))))
    if nu == 2.9:
        out["spectral_extrema"] = spectral_extrema(measured, -f_level, f_level**2+a+mass, n, beta)
        if out["spectral_extrema"]["budget"] > 3.:
            out["spectral_extrema_32"] = spectral_extrema(measured[:, :32], -f_level,
                                                         f_level**2+a+mass, n, beta)
            out["spectral_extrema_without_moments"] = spectral_extrema(
                measured, -f_level, f_level**2+a+mass, n, beta, enforce_moments=False)
    return out


def ipt(branch, size, root, parameters, inputs):
    directory = root / f"third_axis{int(size == 1024)}" / ("A_"+branch)
    csv_path = directory/"axis.csv"
    inputs[str(csv_path)] = hash_file(csv_path)
    u, w, v = [parameters[key] for key in ("u", "w", "v")]
    out = {}
    for row in table(csv_path):
        r = {k: float(row[k]) for k in ("nu", "mu", "mu_c", "mu_f", "nf", "pair", "margin",
                                        "moment", "charge_error", "ds", "midpoint", "gf0_im")}
        n, d, nu, c = (r[key] for key in ("nf", "pair", "nu", "mu_c"))
        vf, vc = 8*n-4, nu-(8*n-4)
        if (abs(c+w*vf+v*vc-r["mu"]) > 1.e-7 or abs(r["mu"]-w*vc-r["mu_f"]) > 1.e-7
                or abs(d-lower_pair(n)-r["margin"]) > 1.e-9 or abs(moment(n, d, u)-r["moment"]) > 1.e-7):
            raise ValueError(f"IPT column convention differs: {directory}")
        r["f_level"] = r["mu_f"]-7*u*(n-.5)
        out[f"{nu:.1f}"] = r
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    inputs, result, ct, refs = {}, {}, {}, {}
    recorded = args.root / "third_results_first"
    for name in ("run.json", "states.csv", "projections.csv"):
        path = recorded/name
        inputs[str(path)] = hash_file(path)
    projections = table(recorded/"projections.csv")
    params = None
    for series, size, frequencies in PROJECTIONS:
        refs[series] = {}
        for branch in ("low", "high"):
            subgroup = args.root / series / ("A_"+branch)
            if params is None:
                params = json.loads((subgroup/"+2.9000"/"run.json").read_text())["settings"]["settings"]["parameters"]
            refs[series][branch] = ipt(branch, size, args.root, params, inputs)
            targets = (2.7, 2.8, 2.9, 3., 3.1) if series == "third_ct" and branch == "low" else (2.9,)
            for nu in targets:
                row = folder_data(subgroup/f"{nu:+.4f}", args.root, size, frequencies, inputs)
                row["projected"] = [{key: v if key == "trial" else float(v) for key, v in s.items()
                                     if key in ("trial", "mid_projected", "mid_lattice", "dorder",
                                                "dd_max", "dcharge_lat", "dn_projected")}
                                    for s in projections if s["batch"] == series
                                    and s["series"] == "A_"+branch and float(s["nu"]) == nu]
                ct[f"{series}_{branch}_{nu:.1f}"] = row

    # At one filling two archives intentionally differ in the medium, but the physical source must match.
    if len({row["seed"] for row in ct.values()}) != len(ct) or len(
            {tuple(row["Hamiltonian"].items()) for row in ct.values()}) != 1:
        raise ValueError("Seeds or Hamiltonian sources differ")
    for series, _, _ in PROJECTIONS:
        low, high = [refs[series][branch]["2.9"] for branch in ("low", "high")]
        if not low["mu"] < high["mu"] or not low["mu_c"] < high["mu_c"]:
            raise ValueError("IPT branch order changed")
        for branch in ("low", "high"):
            row = ct[f"{series}_{branch}_2.9"]
            row["selection"] = {}
            for k, j in (("mu", "mu"), ("mu_c", "mu_c"), ("mu_f", "mu_f"), ("f_level", "f_level"),
                         ("S", "midpoint")):
                x, y = low[j], high[j]
                row["selection"][k] = dict(midpoint=(x+y)/2, low_error=abs(row[k]-x), high_error=abs(row[k]-y))

    result.update(parameters=params, input_sha256=inputs, ct=ct, ipt=refs,
                  atom=atomic_control(BETA, params["u"], 120.75),
                  instrument_counterexample=instrument_counterexample(BETA))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False, default=float)+"\n")


if __name__ == "__main__":
    main()
