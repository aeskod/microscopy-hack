"""Compare integer-filling weight redistribution in the supplied QMC, IPT and STM maps."""

import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.signal import fftconvolve

from cascade_science.thermal_filter import instrument


KB = 0.08617333262  # meV/K
WONG = (6., 1.)
OH = (0.25, 0.5)
QMC_NAMES = {2: "aw_tot.dat", 3: "aw_tot.dat", 5: "A_tot.csv", 6: "Aw_tot.dat"}
MODEL = "th1.06_xi10_eps6"
CENTERS = (-3., -2.5, -2., -1.5, -1., 1., 1.5, 2., 2.5, 3.)
OFFSETS = np.array([-.4, -.3, -.1, 0., .1, .3, .4])
COEFFICIENTS = np.array([-1/4, -1/4, 1/3, 1/3, 1/3, -1/4, -1/4])
WINDOWS = {"main": (3, 8, 25, 30), "narrow": (2, 6, 18, 24),
           "wide": (4, 10, 29, 32)}
FEATURES = ("center", "left", "right", "wings")


def qmc(q, index, paths, diagnostics, duplicate_choice=0):
    folder = q / f"cascade_plot_{index}"
    if index == 1:
        files = [folder / name for name in ("nu.dat", "w.dat", "cascades_full.dat")]
        paths.update(files)
        nu, w, a = map(np.loadtxt, files)
        if a.shape != (len(nu), len(w)) or not np.isfinite(a).all():
            raise ValueError("Bad matrix for map 1")
        w = np.round(w, 10)
        unique, first, counts = np.unique(w, return_index=True, return_counts=True)
        duplicate_difference = 0.
        for j in np.flatnonzero(counts > 1):
            values = a[:, w == unique[j]]
            duplicate_difference = max(duplicate_difference, float(np.ptp(values, axis=1).max()))
            a[:, first[j]] = values.mean(axis=1)
        diagnostics.update(qmc1_duplicate_energies=int(len(w)-len(unique)),
                           qmc1_duplicate_max_abs_diff=duplicate_difference,
                           qmc1_max_abs=float(abs(a).max()))
        fillings, rows, repeats = np.unique(nu, return_index=True, return_counts=True)
        for j in np.flatnonzero(repeats > 1):
            same = np.flatnonzero(nu == fillings[j])
            diagnostics[f"qmc1_repeat_nu={fillings[j]:g}"] = dict(rows=same.tolist(),
                                                                 max_difference=float(np.ptp(a[same], axis=0).max()))
            rows[j] = same[duplicate_choice]
        return fillings, unique, a[rows][:, first]

    path = folder / QMC_NAMES[index]
    paths.add(path)
    a = np.loadtxt(path, delimiter="," if index == 5 else None, skiprows=int(index == 5))
    nu, ni = np.unique(a[:, 0], return_inverse=True)
    w, wi = np.unique(a[:, 1], return_inverse=True)
    if len(np.unique(ni*len(w)+wi)) != len(nu)*len(w) or len(a) != len(nu)*len(w):
        raise ValueError(f"Missing or duplicated coordinates in {path}")
    values = np.empty((len(nu), len(w)))
    values[ni, wi] = a[:, 2]
    if index == 5:
        # The source README specifies reflection for the electron branch.
        native = nu <= 0
        return nu[native], w, values[native]
    return nu-12, w, values


def load_maps(data, bank, paths, diagnostics):
    maps = {}
    for i in (1, 2, 3, 5, 6):
        nu, w, a = qmc(data / "theory/qmc", i, paths, diagnostics)
        maps[f"qmc{i}"] = nu, w, a, (WONG, OH)
    nu, w, a = qmc(data / "theory/qmc", 1, paths, diagnostics, duplicate_choice=1)
    maps["qmc1-other-minus2"] = nu, w, a, (WONG, OH)

    for level in ("archive", "quarter"):
        path = bank / level / f"{MODEL}.npz"
        paths.add(path)
        with np.load(path, allow_pickle=False) as z:
            if str(z["model"]) != MODEL or str(z["level"]) != level or float(z["T"]) != 11.6:
                raise ValueError(f"Unexpected IPT metadata in {path}")
            nu, w, p6, present, verified = (z[k] for k in ("nu", "w", "p6", "present", "verified"))
        if p6.shape != (len(nu), 2, len(w)):
            raise ValueError(f"Unexpected p6 layout in {path}")
        diagnostics[f"ipt_{level}_present_unverified"] = nu[present & ~verified].tolist()
        maps[f"ipt-{level}"] = nu[present], w, p6[present].sum(axis=1), (OH,)
        maps[f"ipt-{level}-f"] = nu[present], w, p6[present, 0], (OH,)
        if level == "quarter":
            keep = present & verified
            maps["ipt-quarter-verified"] = nu[keep], w, p6[keep].sum(axis=1), (OH,)

    for name, folder, panel, other in (("Wong", "wong2020", "fig1c_low_res", OH),
                                       ("Wong-high", "wong2020", "fig1c_high_res", OH),
                                       ("Oh", "oh2021", "fig1c", WONG)):
        root = data / "experiment" / folder
        path, meta = root / f"{panel}.npz", root / "meta.json"
        paths.update((path, meta))
        gate = json.loads(meta.read_text())["panels"][panel]["gate_to_filling"]
        with np.load(path, allow_pickle=False) as z:
            nu = (z["gate"] - gate["V_g_cnp"]) / gate["V_per_nu"]
            maps[name] = nu, z["bias"], z["didv"].T, (other,)
    return maps


def response(step, settings):
    result = np.ones(1)
    for temp, rms in settings:
        pad = int(np.ceil((24*temp*KB + np.sqrt(2)*rms)/step))
        grid = np.arange(-pad, pad+1)*step
        one = instrument(grid, 1/(KB*temp), rms, nodes=128)
        result = np.convolve(result, one/one.sum())
    if not np.allclose(result, result[::-1], atol=1.e-13, rtol=0):
        raise ArithmeticError("Asymmetric instrument")
    return result


def apply_resolution(nu, w, a, settings, step, interpolation):
    if (np.any(np.diff(nu) <= 0) or np.any(np.diff(w) <= 0)
            or a.shape != (len(nu), len(w)) or not np.isfinite(a).all()):
        raise ValueError("Invalid source axes or spectra")
    response_values = response(step, settings)
    limit = int(round(32/step))
    pad = len(response_values)//2
    energy = np.arange(-limit-pad, limit+pad+1)*step
    if interpolation == "linear":
        samples = interp1d(w, a, axis=1, bounds_error=False, fill_value=0)(energy)
    else:
        samples = PchipInterpolator(w, a, axis=1, extrapolate=False)(energy)
        samples[:, (energy < w[0]) | (energy > w[-1])] = 0
    covered = ((energy >= w[0]) & (energy <= w[-1])).astype(float)
    mass = fftconvolve(covered, response_values, mode="valid")
    convolved = fftconvolve(samples, response_values[None, :], mode="valid", axes=1)
    if min(mass) < 0.999:
        raise ValueError("Missing instrument support in integration window")
    return np.arange(-limit, limit+1)*step, convolved/mass, float(min(mass))


def fractions(w, spectra, limits):
    central, inner, outer, norm = limits

    def integral(lo, hi):
        keep = (w >= lo-1.e-10) & (w <= hi+1.e-10)
        return np.trapezoid(spectra[:, keep], w[keep], axis=1)

    denominator = integral(-norm, norm)
    denominator[denominator <= 0] = np.nan
    center, left, right = (integral(*bounds)/denominator for bounds in
                           ((-central, central), (-outer, -inner), (inner, outer)))
    return np.column_stack((center, left, right, left+right))


def interpolate_filling(nu, values, targets):
    if len(nu) < 2:
        return None
    j = np.clip(np.searchsorted(nu, targets), 1, len(nu)-1)
    width = nu[j] - nu[j-1]
    exact = np.isclose(targets, nu[j], atol=1.e-9, rtol=0) | np.isclose(
        targets, nu[j-1], atol=1.e-9, rtol=0)
    if (np.any((targets < nu[0]-1.e-9) | (targets > nu[-1]+1.e-9))
            or np.any((~exact) & (width > .16))):
        return None
    return interp1d(nu, values, axis=0, bounds_error=False)(np.clip(targets, nu[0], nu[-1]))


def features(name, nu, w, a, shift, window):
    native = fractions(w, a, window)
    valid = np.isfinite(native).all(axis=1)
    contrast = {}
    for event in CENTERS:
        reflected = (event > 0 and name == "qmc5") or (event < 0 and name.startswith("ipt-"))
        targets = event + OFFSETS + shift
        values = interpolate_filling(nu[valid], native[valid], -targets if reflected else targets)
        if values is None:
            continue
        delta = COEFFICIENTS @ values
        if reflected:
            delta = delta[[0, 2, 1, 3]]
        contrast[event] = delta
    return contrast


def scores(contrast, models, panels=("Wong", "Oh", "Wong-high")):
    studies = {"electron": (1., 2.), "electron3": (3.,), "hole": (-1., -2.), "hole3": (-3.,),
               **{f"nu={event:g}": (event,) for event in (1., 2., -1., -2.)}}
    for panel in panels:
        for group, events in studies.items():
            if any(event not in contrast[panel] for event in events):
                continue
            obs = np.stack([contrast[panel][event][[0, 3]] for event in events])
            for name in (*models, "zero"):
                if name == "zero":
                    pred = np.zeros_like(obs)
                elif all(event in contrast[name] for event in events):
                    pred = np.stack([contrast[name][event][[0, 3]] for event in events])
                else:
                    continue
                yield (panel, group, name, np.sqrt(np.mean((pred-obs)**2)),
                       np.count_nonzero(np.sign(obs) == np.sign(pred)), obs.size)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def self_check():
    if (abs(COEFFICIENTS.sum()) > 1.e-12 or abs(COEFFICIENTS@OFFSETS) > 1.e-12
            or abs(response(.025, (WONG, OH)).sum()-1) > 1.e-12):
        raise ArithmeticError("Trend cancellation or instrument normalization failed")
    nu = np.arange(0, 3.81, .1)
    w = np.arange(-2000, 2001)*.025
    ones = np.ones((len(nu), len(w)))
    axis, filtered, _ = apply_resolution(nu, w, ones, (WONG, OH), .025, "linear")
    if not np.allclose(filtered, 1, atol=1.e-12, rtol=0):
        raise ArithmeticError("Constant spectrum changed")
    shape = filtered + np.cos(2*np.pi*nu[:, None])*np.exp(-(axis[None, :]/2)**2)*.5
    demo = features("Wong", nu, axis, shape, 0., WINDOWS["main"])
    if not (demo[1.][0] > 0 and demo[1.][3] < 0 and demo[1.5][0] < 0):
        raise ArithmeticError("Synthetic periodic transfer returned wrong signs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bank", type=Path, default=Path("outputs/instruments"))
    args = parser.parse_args()
    data = Path(os.environ["CASCADE_HUNTERS_DATA"])
    if data.name != "cascade-hunters-1f0c22f":
        raise ValueError("Use snapshot 1f0c22f")
    args.out.mkdir(parents=True)
    self_check()
    paths, details = {Path(__file__)}, {}
    maps = load_maps(data, args.bank, paths, details)
    resolutions, input_shapes, excluded, all_features, all_scores = {}, {}, {}, [], []
    devices = ("Wong", "Oh", "Wong-high")
    models = [name for name in maps if name not in devices]
    for interpolation, step in (("linear", .025), ("linear", .05), ("pchip", .025)):
        processed = {}
        for name, (nu, w, a, settings) in maps.items():
            try:
                axis, filtered, mass = apply_resolution(nu, w, a, settings, step, interpolation)
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
            processed[name] = nu, axis, filtered
            input_shapes[name] = dict(nu=len(nu), w=len(w), min_nu=float(nu[0]), max_nu=float(nu[-1]),
                                      max_nu_spacing=float(np.diff(nu).max()))
            resolutions[f"{name}/{interpolation}/{step}"] = mass
            if interpolation == "linear" and step == .025:
                excluded[name] = {key: nu[~np.isfinite(fractions(axis, filtered, bands)).all(axis=1)].tolist()
                                  for key, bands in WINDOWS.items()}
        for window_name, window in WINDOWS.items():
            for shift in (0., -.05, .05):
                case = (interpolation, step, window_name, shift)
                contrast = {name: features(name, *grid, shift if name in devices else 0., window)
                            for name, grid in processed.items()}
                all_features.extend((*case, name, event, *delta) for name, result in contrast.items()
                                    for event, delta in result.items())
                all_scores.extend((*case, *row) for row in scores(contrast, models))

    prefix = ("interpolation", "step_meV", "window", "experimental_shift_nu")
    for filename, header, rows in (
        ("features.csv", (*prefix, "map", "nu", *FEATURES), all_features),
        ("scores.csv", (*prefix, "panel", "group", "model", "rmse", "sign_hits", "num_features"),
         all_scores),
    ):
        with (args.out / filename).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    common = response(.025, (WONG, OH))
    part = common[len(common)//2:]
    width = 2*np.interp(part[0]/2, part[::-1], (np.arange(len(part))*.025)[::-1])
    details.update(instrument=dict(FWHM_meV=float(width), min_retained_mass=resolutions,
                                   components=(WONG, OH)), input_shapes=input_shapes,
                   nonpositive_normalization_nu=excluded,
                   inputs={str(p): digest(p) for p in sorted(paths)}, platform=platform.platform(),
                   numpy=np.__version__, offsets=OFFSETS.tolist(), windows=WINDOWS, seed=None)
    (args.out / "run.json").write_text(json.dumps(details, indent=2)+"\n")


if __name__ == "__main__":
    main()
