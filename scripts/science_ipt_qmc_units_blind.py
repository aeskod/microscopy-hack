"""Audit the original Crippa spectral tables without running bundled code."""

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve, find_peaks
from scipy.special import expit


KB_MEV_K = 0.08617333262
WINDOWS = (10, 25, 50, 100, 150, 200, 250, 300)
# Symmetry, strain and the choice of observable are assigned in for_ai.pdf.
TABLES = {
    "C2": ("cascade_plot_2/aw_tot.dat", 11.6, None, 24, 12),
    "C3": ("cascade_plot_3/aw_tot.dat", 11.6, None, 24, 12),
    "C4G": ("cascade_plot_4/aw_tot_G.dat", 11.6, None, 24, 12),
    "C4K": ("cascade_plot_4/aw_tot_K.dat", 11.6, None, 24, 12),
    "C5": ("cascade_plot_5/A_tot.csv", 5.8, None, 24, 0),
    "C6": ("cascade_plot_6/Aw_tot.dat", 46.4, None, 24, 12),
    "T1": ("temperature_plot_1/aw_10.0.dat", None, -2, 24, 0),
    "T2": ("temperature_plot_2/aw_10.5.dat", None, -1.5, 24, 0),
    "T3": ("temperature_plot_3/aw_12.0.dat", None, 0, 24, 0),
}


@dataclass
class Table:
    axis: np.ndarray
    omega: np.ndarray
    values: np.ndarray
    temperature: float | None
    filling: float | None
    states: int

    def cuts(self) -> Iterator[tuple[float, float, float, np.ndarray]]:
        for x, a in zip(self.axis, self.values, strict=True):
            if self.temperature is None:
                yield x, x, self.filling, a
            else:
                yield x, self.temperature, x, a


def load_tables(root):
    first = root / "cascade_plot_1"
    nu = np.loadtxt(first / "nu.dat")
    raw_w = np.loadtxt(first / "w.dat")
    raw_a = np.loadtxt(first / "cascades_full.dat")
    order = np.argsort(nu, kind="stable")
    omega, group = np.unique(np.round(raw_w, 8), return_inverse=True)
    spectra = np.stack([raw_a[:, group == j].mean(axis=1) for j in range(omega.size)], axis=1)
    tables = {"C1": Table(nu[order], omega, spectra[order], 5.8, None, 32)}
    c1_grid = dict(raw_omega_count=raw_w.size,
                   raw_omega_inversions=int((np.diff(raw_w) < 0).sum()),
                   raw_nu_inversions=int((np.diff(nu) < 0).sum()),
                   unique_nu=int(np.unique(nu).size),
                   max_merged_amplitude_spread=np.max(np.abs(raw_a - spectra[:, group])))
    for name, (path, temperature, filling, states, offset) in TABLES.items():
        csv = path.endswith(".csv")
        raw = np.loadtxt(root / path, delimiter="," if csv else None, skiprows=int(csv))
        axis, row = np.unique(raw[:, 0] - offset, return_inverse=True)
        omega, column = np.unique(raw[:, 1], return_inverse=True)
        indices = row * omega.size + column
        if raw.shape[0] != axis.size * omega.size or np.unique(indices).size != raw.shape[0]:
            raise ValueError(f"Incomplete or repeated rows in {path}")
        spectra = np.empty((axis.size, omega.size))
        spectra[row, column] = raw[:, 2]
        tables[name] = Table(axis, omega, spectra, temperature, filling, states)
    for name, table in tables.items():
        if (
            table.values.shape != (table.axis.size, table.omega.size)
            or not np.all(np.isfinite(table.values))
            or not np.all(np.diff(table.axis) >= 0)
            or not np.all(np.diff(table.omega) > 0)
        ):
            raise ValueError(f"Invalid grid in {name}")
    return tables, c1_grid


def intervals(omega, a, lo, hi):
    inside = (omega > lo) & (omega < hi)
    x = np.r_[lo, omega[inside], hi]
    y = np.r_[np.interp(lo, omega, a), a[inside], np.interp(hi, omega, a)]
    return x, y


def moments(omega, a, temperature):
    zero = np.trapezoid(a, omega)
    occupied = np.trapezoid(a * expit(-omega / (KB_MEV_K * temperature)), omega)
    return zero, occupied


def table_summary(table, momentum=False):
    omega = table.omega
    rows = []
    for x, temperature, filling, a in table.cuts():
        zero, occupied = moments(omega, a, temperature)
        negative = np.trapezoid(np.maximum(-a, 0), omega)
        mass = {}
        occupied_window = {}
        for width in WINDOWS:
            if -width >= omega[0] and width <= omega[-1]:
                cut_w, cut_a = intervals(omega, a, -width, width)
                cut_zero, cut_occupied = moments(cut_w, cut_a, temperature)
                mass[width] = cut_zero / zero
                occupied_window[width] = cut_occupied
        rows.append(dict(x=x, nu=filling, temperature_K=temperature, m0=zero,
                         occupied=occupied, negative_mass=negative,
                         negative_points=int((a < 0).sum()), window_fraction=mass,
                         window_occupied=occupied_window))
    scale = table.states / np.median([row["m0"] for row in rows])
    if not momentum:
        for row in rows:
            n = row["nu"] + table.states / 2
            row["nu_error_native"] = row["occupied"] - n
            row["nu_error_global"] = scale * row["occupied"] - n
            row["nu_error_per_cut"] = table.states * row["occupied"] / row["m0"] - n
    return dict(shape=table.values.shape, axis_min_max=table.axis[[0, -1]].tolist(),
                axis_step_min_max=[np.diff(table.axis).min(), np.diff(table.axis).max()],
                omega_min_max=omega[[0, -1]].tolist(),
                omega_step_min_max=[np.diff(omega).min(), np.diff(omega).max()],
                native_min_max=[table.values.min(), table.values.max()],
                assumed_states=table.states, assumed_global_multiplier=scale,
                rows=rows)


def spectral_shape(x, y):
    unit = y / np.trapezoid(y, x)
    xx, yy = intervals(x, unit, -10, 10)
    lo_peak_mask = (x >= -50) & (x < 0)
    hi_peak_mask = (x >= 0) & (x <= 50)
    central_mask = lo_peak_mask | hi_peak_mask
    central = unit[central_mask]
    peaks, _ = find_peaks(central, prominence=0.05 * central.max())
    return dict(central_weight=np.trapezoid(yy, xx),
                central_peaks_meV=x[central_mask][peaks].tolist(),
                peak_minus_meV=x[lo_peak_mask][unit[lo_peak_mask].argmax()],
                peak_plus_meV=x[hi_peak_mask][unit[hi_peak_mask].argmax()])


def compare(left_w, left_a, right_w, right_a, half_width):
    # Fixed fine grid on common support; interpolation preserves the energy origin.
    x = np.linspace(-half_width, half_width, 1 + 8 * half_width)
    left = np.interp(x, left_w, left_a)
    right = np.interp(x, right_w, right_a)
    power = np.trapezoid(left**2, x)
    multiplier = np.trapezoid(left * right, x) / np.trapezoid(right**2, x)
    result = dict(window_meV=half_width, raw_l2=np.sqrt(np.trapezoid((left-right)**2, x)/power),
                  right_multiplier=multiplier,
                  scaled_l2=np.sqrt(np.trapezoid((left-multiplier*right)**2, x)/power))
    shared = np.intersect1d(left_w, right_w)
    shared = shared[abs(shared) <= half_width]
    if shared.size >= 2:
        sl = np.interp(shared, left_w, left_a)
        sr = np.interp(shared, right_w, right_a)
        scale = np.trapezoid(sl * sr, shared) / np.trapezoid(sr**2, shared)
        result["scaled_l2_on_shared_nodes"] = np.sqrt(
            np.trapezoid((sl - scale * sr)**2, shared) / np.trapezoid(sl**2, shared)
        )
    for sigma in (0, 2, 5):
        l = gaussian_filter1d(left, sigma / 0.25) if sigma else left
        r = gaussian_filter1d(right, sigma / 0.25) if sigma else right
        p = l / np.trapezoid(l, x)
        q = r / np.trapezoid(r, x)
        result[f"blur_{sigma}_meV"] = dict(tv=0.5 * np.trapezoid(abs(p - q), x),
                                         left=spectral_shape(x, l), right=spectral_shape(x, r))
    return result


def select(table, target):
    if target < table.axis[0] or target > table.axis[-1]:
        raise ValueError(f"Target {target} outside {table.axis[[0, -1]]}")
    hi = min(np.searchsorted(table.axis, target), table.axis.size - 1)
    if abs(table.axis[hi] - target) < 1e-9:
        return table.axis[[hi]].tolist(), table.values[hi]
    lo = hi - 1
    bounds = table.axis[[lo, hi]]
    fraction = (target - bounds[0]) / (bounds[1] - bounds[0])
    return bounds.tolist(), (1 - fraction) * table.values[lo] + fraction * table.values[hi]


def intersections(tables):
    results = []
    for cascade in ("C2", "C6"):
        c = tables[cascade]
        for temp in ("T1", "T2", "T3"):
            t = tables[temp]
            near = np.argmin(abs(c.axis - t.filling))
            nu_bounds, c_a = select(c, t.filling)
            t_bounds, t_a = select(t, c.temperature)
            bracket = []
            for bound in t_bounds:
                idx = np.argmin(abs(t.axis - bound))
                bracket.append(dict(temperature_K=bound,
                                    comparison=compare(c.omega, c_a, t.omega, t.values[idx], 100)))
            results.append(dict(cascade=cascade, temperature_series=temp, nu=t.filling,
                                temperature_K=c.temperature, nu_bounds=nu_bounds,
                                temperature_bounds_K=t_bounds, by_temperature_node=bracket,
                                closest_native_nu=c.axis[near],
                                nearest=compare(c.omega, c.values[near], t.omega, t_a, 100),
                                interpolated=[compare(c.omega, c_a, t.omega, t_a, w)
                                              for w in (50, 100, 250)]))
    return results


def temperature_changes(tables):
    results = {}
    for name in ("T1", "T2", "T3"):
        table = tables[name]
        temperatures = table.axis
        baseline, a = select(table, 11.6)
        rows = []
        for target in (5.8, 11.6, 46.4, 100, 200, 300, 580):
            if target < temperatures[0] or target > temperatures[-1]:
                continue
            idx = np.argmin(abs(temperatures - target))
            t = temperatures[idx]
            omega = table.omega
            # STM null model: freeze the 11.6 K spectral function and apply only
            # the derivative of the Fermi function at the comparison temperature.
            f = expit(omega / (KB_MEV_K * t))
            kernel = f * (1 - f)
            thermal_only = fftconvolve(a, kernel / kernel.sum(), mode="same")
            rows.append(dict(temperature_K=t,
                             comparisons=[compare(omega, a, omega, table.values[idx], w)
                                          for w in (50, 100, 250)],
                             thermal_only=compare(omega, thermal_only, omega,
                                                  table.values[idx], 100)))
        results[name] = dict(baseline_K=baseline, recorded_K=temperatures.tolist(), changes=rows)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    root = Path(os.environ["CASCADE_HUNTERS_DATA"]) / "theory/qmc"
    tables, c1_grid = load_tables(root)
    metadata = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                metadata[str(path.relative_to(root))] = file_digest(stream, "sha256").hexdigest()
    report = dict(data_path=str(root), sha256=metadata, c1_grid=c1_grid,
                  tables={k: table_summary(t, k.startswith("C4")) for k, t in tables.items()},
                  intersections=intersections(tables), temperature=temperature_changes(tables))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
