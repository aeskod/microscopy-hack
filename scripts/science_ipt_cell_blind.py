"""Check the thermal secants of an independent charge cell."""

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import sys
import xml.etree.ElementTree as ET
import zipfile
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


KB = Fraction("0.08617333262")
CURVATURE = Fraction("23.095")
CHARGES = tuple(range(-4, 5))
TAILS = tuple(n for n in CHARGES if n not in (0, 1))
FILLINGS = tuple(map(Fraction, (".1", ".3", ".5", ".7")))
COMBINATIONS = {"curvature": (1, -2, 1, 0), "secant": (0, -1, 0, 1)}
ZHANG_ARCHIVE = Path("outputs/primary/zhang/supplementaryFiles_")
ZHANG_WORKBOOK = "41467_2026_76179_MOESM4_ESM.xlsx"
SAITO_CSV = Path("outputs/primary/saito/Fig4.csv")


def probability_ratio_bounds(exponent):
    """Use a rational Taylor sum and geometric remainder for exp(exponent)."""
    term = total = Fraction(1)
    for k in range(1, 161):
        term *= exponent / k
        total += term
    remainder = term * exponent / 161 / (1 - exponent / 162)
    scale = 10**35
    low = (scale / (total + remainder)) // 1
    high = -((-scale / total) // 1)
    return Fraction(low, scale), Fraction(high, scale)


def coefficients(q, include_left, include_right):
    return {
        n: q ** (n * (n - 1) // 2) * (include_left if n < 0 else include_right)
        for n in TAILS
    } | {0: Fraction(1), 1: Fraction(1)}


def root_bounds(x, weights):
    """Bracket the positive zero using exact rational polynomial signs."""
    polynomial = [(n - x) * weights[n] for n in reversed(CHARGES)]

    def sign(y):
        value = Fraction(0)
        for coefficient in polynomial:
            value = value * y + coefficient
        return value

    low, high = Fraction(1, 16), Fraction(4)
    if sign(low) >= 0 or sign(high) <= 0:
        raise ValueError("Initial bracket does not contain the root")
    for _ in range(68):
        middle = (low + high) / 2
        if sign(middle) < 0:
            low = middle
        else:
            high = middle
    return low, high


def scaled_interval(weight, interval):
    a, b = (weight * endpoint for endpoint in interval)
    return min(a, b), max(a, b)


def add_intervals(intervals):
    return tuple(map(sum, zip(*intervals, strict=True)))


def derivative_bounds(x, ratio_bounds, weights):
    """Bound the derivative of ln(y) with respect to each tail coefficient."""
    low, high = ratio_bounds
    denominator_low = (1 - x) * low
    denominator_high = sum(
        n * (n - x) * weights[n] * (low if n < 0 else high) ** n
        for n in CHARGES
    )
    result = {}
    for n in TAILS:
        powers = sorted((low**n, high**n))
        magnitude = powers[0] / denominator_high, powers[1] / denominator_low
        result[n] = scaled_interval(x - n, magnitude)
    return result


def decimal_log(value):
    with localcontext() as context:
        context.prec = 45
        return (Decimal(value.numerator) / Decimal(value.denominator)).ln()


def corner_values(q_low, q_high, left, right):
    # For fixed x the root increases with left coefficients and decreases with right.
    lower_weights = coefficients(q_low, left, False) | {
        n: c for n, c in coefficients(q_high, False, right).items() if n > 1
    }
    upper_weights = coefficients(q_high, left, False) | {
        n: c for n, c in coefficients(q_low, False, right).items() if n > 1
    }
    pad = Decimal("1e-35")
    return [
        (decimal_log(root_bounds(x, lower_weights)[0]) - pad,
         decimal_log(root_bounds(x, upper_weights)[1]) + pad)
        for x in FILLINGS
    ]


def theory_at_temperature(temperature):
    tau = KB * Fraction(temperature)
    q_low, q_high = probability_ratio_bounds(CURVATURE / tau)
    left = coefficients(q_high, True, False)
    right = coefficients(q_high, False, True)
    maximum_weights = coefficients(q_high, True, True)
    derivative = [
        derivative_bounds(
            x, (root_bounds(x, right)[0], root_bounds(x, left)[1]), maximum_weights
        )
        for x in FILLINGS
    ]
    with localcontext() as context:
        context.prec = 45
        tau_decimal = Decimal(tau.numerator) / Decimal(tau.denominator)
        corners = {
            (left, right): corner_values(q_low, q_high, left, right)
            for left, right in ((False, False), (False, True), (True, False), (True, True))
        }
        results = {}
        ranges = {}
        for name, combination in COMBINATIONS.items():
            signs = {}
            ranges[name] = {}
            for n in TAILS:
                low, high = add_intervals(
                    scaled_interval(weight, at_filling[n])
                    for weight, at_filling in zip(combination, derivative, strict=True)
                )
                if low <= 0 <= high:
                    raise ArithmeticError(f"Derivative sign unresolved for {name}, N={n}")
                signs[n] = low > 0
                ranges[name][n] = [float(low), float(high)]
            if len({signs[n] for n in TAILS if n < 0}) != 1:
                raise ArithmeticError(f"Mixed left signs for {name}")
            if len({signs[n] for n in TAILS if n > 1}) != 1:
                raise ArithmeticError(f"Mixed right signs for {name}")
            minimum = corners[not signs[-1], not signs[2]]
            maximum = corners[signs[-1], signs[2]]
            lo = add_intervals(map(scaled_interval, combination, minimum))
            hi = add_intervals(map(scaled_interval, combination, maximum))
            results[name] = [[float(tau_decimal * v) for v in pair] for pair in (lo, hi)]
    return results, ranges


def difference_bounds(hot, cold):
    return {
        name: [
            hot[name][0][0] - cold[name][1][1] - 1e-12,
            hot[name][1][1] - cold[name][0][0] + 1e-12,
        ]
        for name in COMBINATIONS
    }


def read_zhang():
    with zipfile.ZipFile(ZHANG_ARCHIVE) as archive:
        workbook = archive.read(ZHANG_WORKBOOK)
    with zipfile.ZipFile(io.BytesIO(workbook)) as archive:
        root = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    rows = np.array([
        [float(value.text) for value in row.findall("{*}c/{*}v")]
        for row in root.findall("{*}sheetData/{*}row")
    ])
    if rows.shape != (79 * 301, 3):
        raise ValueError(f"Unexpected Zhang sheet shape {rows.shape}")
    return {
        t: (values[:, 0], 0.67 * values[:, 2])
        for t in ("11.40675", "40.75045")
        for values in [rows[rows[:, 1] == float(t)]]
    }, hashlib.sha256(workbook).hexdigest()


def read_saito():
    with SAITO_CSV.open(encoding="utf-8-sig", newline="") as file:
        header, *rows = csv.reader(file)
    return {
        t: tuple(np.array([
            [float(row[i + 1]), float(row[i + 2])] for row in rows if row[i + 2]
        ]).T)
        for t in ("12", "40")
        for i in [header.index(t + "K")]
    }


def integrate(curve, stride=1, phase=0, shift=0, stretch=1, method="linear"):
    grid, values = curve
    grid, values = grid[phase::stride], values[phase::stride]
    if not np.all(np.diff(grid) > 0):
        raise ValueError("Grid must be increasing")
    targets = stretch * np.array(FILLINGS, dtype=float) + shift
    if targets[0] < grid[0] or targets[-1] > grid[-1]:
        raise ValueError("Requested fillings outside source data")
    if method == "pchip":
        primitive = PchipInterpolator(grid, values).antiderivative()
        return primitive(targets) - primitive(targets[0])
    points = np.unique(np.r_[grid[(grid > targets[0]) & (grid < targets[-1])], targets])
    y = np.interp(points, grid, values)
    cumulative = np.r_[0.0, np.cumsum((y[:-1] + y[1:]) * np.diff(points) / 2)]
    return cumulative[np.searchsorted(points, targets)]


def observed(cold, hot, **kwargs):
    change = integrate(hot, **kwargs) - integrate(cold, **kwargs)
    return {name: float(np.dot(weights, change)) for name, weights in COMBINATIONS.items()}


def calibration_bounds(cold, hot):
    """Cover the full perturbation rectangle using a Lipschitz bound on each cell."""
    shifts = np.linspace(-0.01, 0.01, 21)
    stretches = np.linspace(0.98, 1.02, 21)
    results = [
        observed(cold, hot, shift=shift, stretch=stretch)
        for shift in shifts
        for stretch in stretches
    ]
    # The difference of the linear interpolants reaches each extremum at a knot.
    low, high = 0.98 * 0.1 - 0.01, 1.02 * 0.7 + 0.01
    knots = np.unique(np.r_[low, high, cold[0], hot[0]])
    knots = knots[(knots >= low) & (knots <= high)]
    max_integrand = max(abs(np.interp(knots, *hot) - np.interp(knots, *cold)))
    ranges = {}
    for name, weights in COMBINATIONS.items():
        margin = max_integrand * sum(
            abs(w) * (0.0005 + 0.001 * float(x))
            for w, x in zip(weights, FILLINGS, strict=True)
        )
        ranges[name] = [
            min(item[name] for item in results) - margin,
            max(item[name] for item in results) + margin,
        ]
    return ranges


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def study(curves):
    cold_t, hot_t = curves
    cold, hot = curves.values()
    cold_theory, cold_derivatives = theory_at_temperature(cold_t)
    hot_theory, hot_derivatives = theory_at_temperature(hot_t)
    bounds = difference_bounds(hot_theory, cold_theory)
    published = observed(cold, hot)
    gaps = {
        name: max(low - published[name], published[name] - high, 0)
        for name, (low, high) in bounds.items()
    }
    return {
        "temperatures_K": [cold_t, hot_t],
        "grid_sizes": [len(curve[0]) for curve in curves.values()],
        "theory_difference_meV": bounds,
        "theory_corners_cold_meV": cold_theory,
        "theory_corners_hot_meV": hot_theory,
        "derivative_sign_brackets_cold": cold_derivatives,
        "derivative_sign_brackets_hot": hot_derivatives,
        "observed_difference_meV": published,
        "gap_meV": gaps,
        "necessary_uniform_derivative_correction_meV_per_filling": {
            name: gap / 0.4 for name, gap in gaps.items()
        },
        "pchip_meV": observed(cold, hot, method="pchip"),
        "stride_two_meV": [observed(cold, hot, stride=2, phase=i) for i in range(2)],
        "calibration_outer_meV": calibration_bounds(cold, hot),
    }


def compare_snapshot(zhang):
    path = Path(os.environ["CASCADE_HUNTERS_DATA"]) / "experiment/zhang2026/fig2b_dmu_dn.npz"
    with np.load(path) as snapshot:
        snapshot_curves = {}
        for temperature in zhang:
            index = np.flatnonzero(snapshot["T_K"] == float(temperature)).item()
            snapshot_curves[temperature] = (snapshot["nu"], 0.67 * snapshot["dmu_dn"][index])
    return {
        "sha256": digest(path),
        "temperature_max_grid_error": {
            t: float(max(abs(zhang[t][0] - snapshot_curves[t][0]))) for t in zhang
        },
        "temperature_max_value_error": {
            t: float(max(abs(zhang[t][1] - snapshot_curves[t][1]))) for t in zhang
        },
        "observed_difference_meV": observed(*snapshot_curves.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    if output.exists():
        raise FileExistsError(output)
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 1:
        raise RuntimeError("Pin the calculation to one logical CPU")
    cpuinfo = Path("/proc/cpuinfo").read_text()
    zhang_data, workbook_hash = read_zhang()
    report = {
        "parameters": {"k_B_meV_per_K": str(float(KB)), "curvature_meV": str(float(CURVATURE))},
        "seed": None,
        "environment": {
            "cpu": next(line.split(":", 1)[1].strip() for line in cpuinfo.splitlines()
                        if line.startswith("model name")),
            "affinity": affinity,
            "platform": platform.platform(),
            "python": sys.version,
            "numpy": np.__version__,
            "revision": os.environ.get("STUDY_REVISION"),
            "command": sys.argv,
        },
        "sha256": {
            **{str(path): digest(path) for path in (ZHANG_ARCHIVE, SAITO_CSV, Path(__file__))},
            ZHANG_WORKBOOK: workbook_hash,
        },
        "zhang": study(zhang_data),
        "zhang_snapshot": compare_snapshot(zhang_data),
        "saito": study(read_saito()),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    for name in ("zhang", "saito"):
        print(name, {key: report[name][key] for key in (
            "theory_difference_meV", "observed_difference_meV", "gap_meV",
            "pchip_meV", "stride_two_meV", "calibration_outer_meV",
        )})
    print("zhang_snapshot", report["zhang_snapshot"])


if __name__ == "__main__":
    main()
