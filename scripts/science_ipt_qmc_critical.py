"""Challenge the fixed-amplitude CT-QMC/IPT comparison using frozen holdouts."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

import science_ipt_qmc_blind as source


DEVICES = ("Wong", "Oh")
ELECTRON = (1., 2.)
HOLE = (-1., -2.)
EVENTS = (-3., -2.5, -2., -1.5, -1., 1., 1.5, 2., 2.5, 3.)
MODELS = (
    "qmc1", "qmc1-other-minus2", "qmc2", "qmc3", "qmc5", "qmc6",
    "ipt-archive", "ipt-quarter", "ipt-quarter-verified",
    "ipt-archive-f", "ipt-quarter-f",
)
THREE = (0, 1, 2)
TWO = (0, 3)
CENTER = (0,)
WINGS = (1, 2)
SHIFTS = (0., -.05, .05, -.15, .15, -.25, .25)
METHODS = ("row", "constant", "quadratic", "flat1", "flat3", "flat9")
OFFSETS = np.arange(-4., 5.) / 10
CORE = abs(OFFSETS) <= .1001
FLANK = ~CORE


def quadratic_weights():
    design = np.column_stack((np.ones(9), OFFSETS, OFFSETS**2))
    weights = np.zeros(9)
    weights[CORE] = 1 / CORE.sum()
    weights[FLANK] = -design[CORE].mean(axis=0) @ np.linalg.pinv(design[FLANK])
    return weights


def band_integrals(energy, spectra, limits):
    central, inner, outer, norm = limits
    bounds = ((-central, central), (-outer, -inner), (inner, outer), (-norm, norm))
    columns = []
    for low, high in bounds:
        mask = (energy >= low - 1.e-9) & (energy <= high + 1.e-9)
        columns.append(np.trapezoid(spectra[:, mask], energy[mask], axis=1))
    return np.column_stack(columns)


def contrast(name, nu, bands, denominator_width, feature_widths, event, shift, method):
    reflected = (name == "qmc5" and event > 0) or (name.startswith("ipt-") and event < 0)
    offsets = OFFSETS if method == "quadratic" else source.OFFSETS
    weights = quadratic_weights() if method == "quadratic" else source.COEFFICIENTS
    target = event + offsets + shift
    if reflected:
        target = -target
    keep = bands[:, 3] > 0
    numerator, denominator = bands[:, :3], bands[:, 3]
    if method.startswith("flat"):
        background = int(method[4:]) * np.median(denominator[keep])
        numerator = numerator + background * feature_widths / denominator_width
        denominator = denominator + background
    if method == "constant":
        values = source.interpolate_filling(nu[keep], bands[keep], target)
        if values is None:
            return None
        delta = weights @ values[:, :3] / values[:, 3].mean()
    else:
        values = source.interpolate_filling(
            nu[keep], numerator[keep] / denominator[keep, None], target,
        )
        if values is None:
            return None
        delta = weights @ values
    if reflected:
        delta = delta[[0, 2, 1]]
    return np.r_[delta, delta[1:].sum()]


def read_published(path):
    with path.open(newline="") as stream:
        return {
            (row["map"], float(row["nu"]), row["window"], float(row["experimental_shift_nu"])):
            np.array([float(row[key]) for key in source.FEATURES])
            for row in csv.DictReader(stream)
            if row["interpolation"] == "linear" and float(row["step_meV"]) == .025
            and (float(row["experimental_shift_nu"]) == 0. or row["map"] in (*DEVICES, "Wong-high"))
        }


def collect(data, bank, published):
    paths, diagnostics = set(), {}
    maps = source.load_maps(data, bank, paths, diagnostics)
    functions = {}
    flux = {}
    totals = {}
    for name, (nu, energy, spectra, settings) in maps.items():
        axis, filtered, support = source.apply_resolution(nu, energy, spectra, settings, .025, "linear")
        totals[name] = {
            "n_nu": len(nu), "range_nu": [min(nu), max(nu)],
            "n_energy": len(energy), "range_meV": [min(energy), max(energy)],
            "min_kernel_mass": support,
        }
        shifts = SHIFTS if name in (*DEVICES, "Wong-high") else (0.,)
        for window, limits in source.WINDOWS.items():
            central, inner, outer, norm = limits
            bands = band_integrals(axis, filtered, limits)
            if window == "main":
                flux[name] = [
                    (float(v), *map(float, row)) for v, row in zip(nu, bands)
                ]
            widths = np.array([2*central, outer-inner, outer-inner])
            for method in METHODS:
                for shift in shifts:
                    for event in EVENTS:
                        key = (window, method, shift, name, event)
                        delta = contrast(name, nu, bands, 2*norm, widths, event, shift, method)
                        if delta is not None:
                            functions[key] = delta

    reference = {
        (name, event, window, shift): value
        for (window, method, shift, name, event), value in functions.items()
        if method == "row" and shift in (0., -.05, .05)
    }
    if reference.keys() != published.keys():
        mismatch = reference.keys() ^ published.keys()
        raise AssertionError(f"Published contrast coverage changed at {len(mismatch)} keys")
    max_error = max(float(abs(reference[key] - value).max()) for key, value in published.items())
    if max_error > 1.e-12:
        raise AssertionError(f"Published contrast differs by {max_error}")
    return functions, flux, {
        "inputs": {str(path): source.digest(path) for path in sorted(paths)},
        "max_published_contrast_difference": max_error,
        "published_distinct_contrasts_replayed": len(published),
        "source_diagnostics": diagnostics, "axes": totals,
    }


def fit_gain(predictor, observation):
    denominator = predictor @ predictor
    return max(0., float((predictor @ observation) / denominator)) if denominator > 0 else 0.


def scores(predictor, observation):
    norm = np.linalg.norm(predictor) * np.linalg.norm(observation)
    cosine = float(predictor @ observation / norm) if norm else np.nan
    gain = fit_gain(predictor, observation)
    return {
        "zero_sse": float(observation @ observation),
        "fixed_sse": float((predictor - observation) @ (predictor - observation)),
        "cosine": cosine, "oracle_positive_gain": gain,
        "oracle_positive_sse": float((gain*predictor - observation) @ (gain*predictor - observation)),
    }


def stack(features, window, method, shift, name, events, channels):
    entries = [features.get((window, method, shift, name, event)) for event in events]
    if any(value is None for value in entries):
        return None
    return np.concatenate([value[list(channels)] for value in entries])


def diagnostics(features):
    groups = {"electron": ELECTRON, "hole": HOLE,
              **{f"{event:g}": (event,) for event in EVENTS}}
    for window in source.WINDOWS:
        for method in METHODS:
            for shift in SHIFTS:
                for device in (*DEVICES, "Wong-high"):
                    for group, events in groups.items():
                        for channel, columns in (("combined", TWO), ("separate", THREE)):
                            obs = stack(features, window, method, shift, device, events, columns)
                            if obs is None:
                                continue
                            for model in MODELS:
                                pred = stack(features, window, method, 0., model, events, columns)
                                if pred is None:
                                    continue
                                yield {"window": window, "method": method, "shift_nu": shift,
                                       "device": device, "group": group, "channel": channel,
                                       "model": model, "n": len(obs), **scores(pred, obs)}


def holdout_folds():
    for train, test in (DEVICES, DEVICES[::-1]):
        for first, second in (ELECTRON, ELECTRON[::-1]):
            yield "double_electron", train, (first,), test, (second,)
        for first, second in (HOLE, HOLE[::-1]):
            yield "double_hole", train, (first,), test, (second,)
        yield "device_electron", train, ELECTRON, test, ELECTRON
        yield "electron_to_hole", train, ELECTRON, test, HOLE
        yield "electron_to_3", train, ELECTRON, test, (3.,)


def predictions(features, window, method, events, columns):
    canonical = np.tile(np.array([-2., 1., 1., 2.])[list(columns)], len(events))
    return {"canonical": canonical, **{
        model: stack(features, window, method, 0., model, events, columns)
        for model in MODELS
    }}


def transfer(features):
    for window in source.WINDOWS:
        for method in ("row", "constant", "quadratic"):
            for shift in (0., -.05, .05):
                for split, train, known, test, unknown in holdout_folds():
                    for channel, learn, predict in (("combined", TWO, TWO), ("separate", THREE, THREE),
                                                    ("center_to_wings", CENTER, WINGS)):
                        observed_train = stack(features, window, method, 0., train, known, learn)
                        observed_test = stack(features, window, method, shift, test, unknown, predict)
                        if observed_train is None or observed_test is None:
                            continue
                        learn_vectors = predictions(features, window, method, known, learn)
                        test_vectors = predictions(features, window, method, unknown, predict)
                        zero_sse = float(observed_test @ observed_test)
                        repeat = stack(features, window, method, 0., train, known, predict)
                        if split == "electron_to_hole" and predict == WINGS:
                            repeat = repeat.reshape(-1, 2)[:, ::-1].ravel()
                        elif split == "electron_to_hole" and predict == THREE:
                            repeat = repeat.reshape(-1, 3)[:, [0, 2, 1]].ravel()
                        # Do not reuse a different transition merely because the arrays align.
                        if split != "device_electron":
                            repeat = np.tile(repeat.reshape(len(known), -1).mean(axis=0), len(unknown))
                        for model, test_vector in (*test_vectors.items(), ("repeat", repeat)):
                            if test_vector is None:
                                continue
                            if model == "repeat":
                                gain = 1.
                            else:
                                learn_vector = learn_vectors[model]
                                if learn_vector is None:
                                    continue
                                gain = fit_gain(learn_vector, observed_train)
                            residual = gain*test_vector - observed_test
                            yield {
                                "window": window, "method": method, "shift_nu": shift, "split": split,
                                "train_device": train, "train_nu": " ".join(map(str, known)),
                                "test_device": test, "test_nu": " ".join(map(str, unknown)),
                                "channel": channel, "model": model, "n": len(observed_test),
                                "train_gain": gain, "heldout_sse": float(residual @ residual),
                                "zero_sse": zero_sse,
                            }


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=first)
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def self_check():
    weights = quadratic_weights()
    assert max(abs(weights @ OFFSETS**i) for i in range(3)) < 1.e-12
    assert np.isclose(weights[CORE].sum(), 1.)
    assert np.isclose(source.COEFFICIENTS @ source.OFFSETS**2, -.11833333333333333)
    for predictor, observed, expected in (([2., -1.], [1., -.5], .5), ([1., 0.], [-1., 2.], 0.)):
        assert fit_gain(np.array(predictor), np.array(observed)) == expected
    nu = np.arange(1.6, 2.41, .1)
    ans = np.outer((nu - 2.)**2, np.array([1., 2., 3., 0.]))
    ans += np.array([1., 1., 1., 9.])
    for method in ("constant", "quadratic", "row", "flat9"):
        v = contrast("qmc2", nu, ans, 60., np.array([6., 17., 17.]), 2., 0., method)
        expected = source.COEFFICIENTS @ source.OFFSETS**2 / 9
        expected = {"constant": expected, "row": expected, "quadratic": 0., "flat9": expected/10}[method]
        np.testing.assert_allclose(v, expected*np.array([1., 2., 3., 5.]), atol=1.e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank", type=Path, default=Path("outputs/instruments"))
    parser.add_argument("--reference", type=Path,
                        default=Path("outputs/qmc_blind.NoHSnB/results/features.csv"))
    args = parser.parse_args()
    data = Path(os.environ["CASCADE_HUNTERS_DATA"])
    if data.name != "cascade-hunters-1f0c22f":
        raise ValueError("Use snapshot 1f0c22f")
    self_check()
    features, flux, metadata = collect(data, args.bank, read_published(args.reference))
    metadata["review_script_sha256"] = source.digest(Path(__file__))
    metadata["source_script_sha256"] = source.digest(Path(source.__file__))
    metadata["published_features_sha256"] = source.digest(args.reference)
    metadata["quadratic_weights"] = quadratic_weights().tolist()
    args.output.mkdir()
    with (args.output / "audit.json").open("w") as stream:
        json.dump(metadata, stream, indent=2)
    write_csv(args.output / "features.csv", (
        {"window": window, "method": method, "shift_nu": shift, "map": name, "nu": event,
         **dict(zip(source.FEATURES, value))}
        for (window, method, shift, name, event), value in features.items()
    ))
    write_csv(args.output / "integrals.csv", (
        {**{"map": name, "nu": nu}, **dict(zip(("A_center", "A_left", "A_right", "A_norm"), masses))}
        for name, array in flux.items() for nu, *masses in array
    ))
    write_csv(args.output / "direction.csv", diagnostics(features))
    write_csv(args.output / "transfer.csv", transfer(features))


if __name__ == "__main__":
    main()
