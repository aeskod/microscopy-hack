"""Fit midpoint averages on original STM voltage grids and find indistinguishable spectra."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csr_matrix, hstack, vstack


KB = 0.08617333262  # meV/K
THRESHOLD = 0.003
PANELS = {
    "wong_low": ("fig_1_bias_low_res", 6.0, 1.0),
    "wong_high": ("fig_1_bias_high_res", 6.0, 1.0),
    "oh_b1f": ("fig1f", 0.2, 0.2),
}


def sech(x):
    small = np.exp(-np.abs(x))
    return 2 * small / (1 + small**2)


def midpoint(energy, temperature):
    t = KB * temperature
    return sech(energy / (2 * t)) / (2 * np.pi * t)


def kernel(displacement, temperature, rms, *, order=None):
    """Trapezoid rule on a full cycle, reduced by reflection to interior nodes."""
    t = KB * temperature
    peak = np.sqrt(2) * rms
    strip = np.arcsinh(np.pi * t / (2 * peak))
    envelope = 2 * np.cosh(strip)**2 / t
    if order is None:
        order = max(16, int(np.ceil(np.log1p(envelope / 1e-12) / (2 * strip))))
    theta = np.pi * np.arange(1, order) / order
    result = np.zeros_like(displacement)
    for x, w in zip(peak * np.cos(theta), 2 * np.sin(theta)**2 / order, strict=True):
        result += w * sech((displacement - x) / (2 * t))**2 / (4 * t)
    return result, envelope / np.expm1(2 * strip * order)


def solve(c, **kwargs):
    options = {"threads": 1, "primal_feasibility_tolerance": 1e-9,
               "dual_feasibility_tolerance": 1e-9}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected", category=OptimizeWarning)
        result = linprog(c, method="highs", options=options, **kwargs)
    if not result.success:
        raise RuntimeError(result.message)
    return result


def sparsify(matrix):
    return csr_matrix(np.where(np.abs(matrix) >= 1e-13, matrix, 0.0))


def positive_average(matrix, target):
    sparse = sparsify(matrix)
    one = csr_matrix(-np.ones((len(target), 1)))
    n = matrix.shape[1]
    result = solve(np.r_[np.zeros(n), 1.0],
                   A_ub=vstack((hstack((-sparse, one)), hstack((sparse, one)))),
                   b_ub=np.r_[-target, target], A_eq=np.r_[np.ones(n), 0.0][None, :], b_eq=[1.0])
    weights = np.maximum(result.x[:-1], 0)
    weights /= weights.sum()
    dual = result.ineqlin.marginals[len(target):] - result.ineqlin.marginals[:len(target)]
    dual /= max(1.0, np.abs(dual).sum())
    lower = dual @ target - np.max(dual @ matrix)
    return weights, max(0.0, lower)


def indistinguishable_pair(matrix, target):
    """Find two spectra with the target gap and minimal maximum STM gap on the atom grid."""
    sparse = sparsify(matrix.T)
    n, m = matrix.shape
    one = csr_matrix(-np.ones((m, 1)))
    result = solve(np.r_[np.zeros(2 * n), 1.0],
                   A_ub=vstack((hstack((sparse, -sparse, one)), hstack((-sparse, sparse, one)),
                                csr_matrix(np.r_[-target, target, 0.0][None, :]))),
                   b_ub=np.r_[np.zeros(2 * m), -(THRESHOLD + 1e-7)],
                   A_eq=[np.r_[np.ones(n), np.zeros(n + 1)], np.r_[np.zeros(n), np.ones(n), 0.0]],
                   b_eq=[1.0, 1.0])
    left, right = np.maximum(result.x[:-1].reshape(2, n), 0)
    left /= left.sum()
    right /= right.sum()
    return left, right


def certify_average(bias, weights, temperature, measured, rms):
    used = weights > 0
    bias, weights = bias[used], weights[used]
    extent = float(np.ceil(np.max(np.abs(bias))) + 18)
    audit = np.linspace(-extent, extent, int(2 * extent / 0.002) + 1)
    mixture = np.empty_like(audit)
    for block in np.array_split(np.arange(len(audit)), 1 + len(audit) // 1000):
        matrix, quadrature_error = kernel(audit[block, None] - bias, measured, rms)
        mixture[block] = matrix @ weights
    target = midpoint(audit, temperature)
    curvature = 1 / (8 * np.pi * (KB * temperature)**3) + 1 / (8 * (KB * measured)**3)
    interpolation_error = curvature * np.max(np.diff(audit))**2 / 8
    interior = np.max(np.abs(target - mixture)) + interpolation_error
    tails = max(target[0], target[-1], mixture[0], mixture[-1])
    return float(max(interior, tails) + quadrature_error + 1e-10)


def evaluate(bias, measured, rms, temperature):
    energy = np.linspace(-16.0, 16.0, 801)
    matrix, quadrature_error = kernel(energy[:, None] - bias, measured, rms)
    target = midpoint(energy, temperature)
    weights, lower = positive_average(matrix, target)
    upper = certify_average(bias, weights, temperature, measured, rms)
    lower = max(0.0, lower - quadrature_error - 1e-10)
    left, right = indistinguishable_pair(matrix, target)
    difference = left - right
    gap = float(target @ difference)
    assert gap > THRESHOLD and lower <= upper
    # Re-evaluate the witness at higher quadrature resolution and on all biases.
    strip = np.arcsinh(np.pi * KB * measured / (2 * np.sqrt(2) * rms))
    audit_order = max(32, int(np.ceil(np.log1p(2 * np.cosh(strip)**2 / (KB * measured * 1e-16)) / strip)))
    used = np.flatnonzero(difference)
    audit, audit_error = kernel(energy[used, None] - bias, measured, rms, order=audit_order)
    signed = difference[used] @ audit
    assert np.max(np.abs(difference @ matrix - signed)) <= 2 * quadrature_error + 1e-10
    max_difference = np.max(np.abs(signed)) + 2 * audit_error + 1e-10
    return dict(
        temperature=temperature, measured_temperature=measured, rms=rms,
        samples=len(bias), limits=bias[[0, -1]].tolist(), gaps=np.diff(bias)[[0, -1]].tolist(),
        optimum_positive_interval=[lower, upper], achieved_gap=gap,
        half_stm_gap_upper=float(max_difference / 2),
        weights=[[float(x), float(w)] for x, w in zip(bias, weights, strict=True) if w > 0],
        left=[[float(x), float(w)] for x, w in zip(energy, left, strict=True) if w > 0],
        right=[[float(x), float(w)] for x, w in zip(energy, right, strict=True) if w > 0],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("originals", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    results = {}
    for name, (filename, measured, rms) in PANELS.items():
        path = options.originals / filename
        bias = np.unique(np.loadtxt(path, usecols=0)) * 1000
        row = dict(source=str(path), sha256=sha256(path.read_bytes()).hexdigest(), runs=[])
        for tm in sorted({6.0, measured}):
            for target in (6.0, 11.6):
                result = evaluate(bias, tm, rms, target)
                row["runs"].append(result)
                print(name, *(result[key] for key in ("measured_temperature", "temperature",
                      "optimum_positive_interval", "achieved_gap", "half_stm_gap_upper")), flush=True)
        results[name] = row
    with options.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
