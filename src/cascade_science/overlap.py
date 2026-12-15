"""Compare two Wong maps on physically overlapping bias and gate axes."""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import RegularGridInterpolator


CHANNELS = ("didv", "current")


def _validate(data):
    for key in ("bias", "gate"):
        axis = data[key]
        if axis.ndim != 1 or axis.size < 2 or not np.isfinite(axis).all():
            raise ValueError(f"{key} must be a finite 1D axis with at least two samples")
        if np.any(np.diff(axis) <= 0):
            raise ValueError(f"{key} must increase strictly")
    shape = (data["bias"].size, data["gate"].size)
    for key in CHANNELS:
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"{key} must be a finite (bias, gate) matrix")


def _bin_edges(lower, upper, width):
    count = int(np.floor((upper - lower) / width))
    if count < 2:
        raise ValueError("Overlap must contain at least two common bins per axis")
    first = lower + (upper - lower - count * width) / 2
    edges = first + np.arange(count + 1) * width
    return np.clip(edges, lower, upper)


def _bin_average(axis, values, edges):
    """Average the piecewise linear reconstruction on the first axis."""
    integral = cumulative_trapezoid(values, axis, initial=0, axis=0)
    left = np.clip(np.searchsorted(axis, edges, side="right") - 1, 0, axis.size - 2)
    fraction = (edges - axis[left]) / (axis[left + 1] - axis[left])
    at_edges = values[left] + fraction[:, None] * (values[left + 1] - values[left])
    integral_edges = integral[left] + (edges - axis[left])[:, None] * (values[left] + at_edges) / 2
    return np.diff(integral_edges, axis=0) / np.diff(edges)[:, None]


def _box_average(data, key, bias_edges, gate_edges):
    bias_average = _bin_average(data["bias"], data[key], bias_edges)
    return _bin_average(data["gate"], bias_average.T, gate_edges).T


def _compare(low, high):
    low_mean = low.mean()
    high_mean = high.mean()
    low_centered = low - low_mean
    high_centered = high - high_mean
    low_variance = np.mean(low_centered**2)
    high_variance = np.mean(high_centered**2)
    covariance = np.mean(low_centered * high_centered)
    denominator = np.sqrt(low_variance * high_variance)
    gain = max(0.0, covariance / high_variance) if high_variance > 0 else 0.0
    offset = low_mean - gain * high_mean
    fitted = gain * high + offset
    residual = low - fitted
    return {
        "pearson_r": float(covariance / denominator) if denominator > 0 else None,
        "rmse_raw": float(np.sqrt(np.mean((low - high)**2))),
        "high_to_low_gain": float(gain),
        "high_to_low_offset": float(offset),
        "rmse_residual": float(np.sqrt(np.mean(residual**2))),
        "max_abs_residual": float(np.max(np.abs(residual))),
    }, fitted, residual


def compare_overlap(low, high):
    """Return serializable metrics and shared coordinate maps (mV, V, nS, nA).

    ``native_low`` interpolates high to the low sample coordinates in bounds.
    ``matched`` averages both bilinear maps in identical disjoint boxes, whose
    widths are twice the coarser median native pitch on each axis. This common
    spatial filter does not model instrumental resolution or establish whether
    the original measurements are independent.
    """
    _validate(low)
    _validate(high)
    native = {}
    summary = {"native": {}, "shared_limits": {}}
    matched = {}
    for key in ("bias", "gate"):
        lower = max(low[key][0], high[key][0])
        upper = min(low[key][-1], high[key][-1])
        summary["shared_limits"][key] = [float(lower), float(upper)]
        native[key] = (low[key] >= lower) & (low[key] <= upper)
        low_pitch = float(np.median(np.diff(low[key])))
        high_pitch = float(np.median(np.diff(high[key])))
        summary["native"][key] = {"low_pitch": low_pitch, "high_pitch": high_pitch}
        matched[key] = _bin_edges(lower, upper, 2 * max(low_pitch, high_pitch))

    direct_axes = {key: low[key][native[key]] for key in ("bias", "gate")}
    direct_query = np.meshgrid(direct_axes["bias"], direct_axes["gate"], indexing="ij")
    direct_grid = np.stack(direct_query, axis=-1)
    matched_axes = {key: (edges[:-1] + edges[1:]) / 2 for key, edges in matched.items()}
    arrays = {
        "native_low_bias": direct_axes["bias"],
        "native_low_gate": direct_axes["gate"],
        "matched_bias": matched_axes["bias"],
        "matched_gate": matched_axes["gate"],
        "matched_bias_edges": matched["bias"],
        "matched_gate_edges": matched["gate"],
    }
    for method, axes in (("native_low", direct_axes), ("matched", matched_axes)):
        summary[method] = {
            "shape": [int(axes[key].size) for key in ("bias", "gate")],
            "points": int(axes["bias"].size * axes["gate"].size),
            "sample_limits": {key: [float(axis[0]), float(axis[-1])] for key, axis in axes.items()},
            "pitch": {key: float(np.median(np.diff(axis))) for key, axis in axes.items()},
        }
    summary["matched"]["box_limits"] = {
        key: [float(edges[0]), float(edges[-1])] for key, edges in matched.items()
    }

    # Source axes are rounded text values. This tolerance is far below either pitch.
    tolerance = 1e-4
    bias_low, bias_high = np.where(np.abs(low["bias"][:, None] - high["bias"]) <= tolerance)
    gate_low, gate_high = np.where(np.abs(low["gate"][:, None] - high["gate"]) <= tolerance)
    coincident = {"tolerance": tolerance, "points": int(bias_low.size * gate_low.size)}
    summary["coincident_coordinates"] = coincident

    for key in CHANNELS:
        if coincident["points"]:
            a = low[key][np.ix_(bias_low, gate_low)]
            b = high[key][np.ix_(bias_high, gate_high)]
            coincident[key], _, _ = _compare(a, b)
        direct_low = low[key][np.ix_(native["bias"], native["gate"])]
        interpolate_high = RegularGridInterpolator((high["bias"], high["gate"]), high[key])
        direct_high = interpolate_high(direct_grid)
        matched_low = _box_average(low, key, matched["bias"], matched["gate"])
        matched_high = _box_average(high, key, matched["bias"], matched["gate"])
        for method, a, b in (("native_low", direct_low, direct_high),
                             ("matched", matched_low, matched_high)):
            metrics, fitted, residual = _compare(a, b)
            summary[method][key] = metrics
            arrays.update({
                f"{method}_{key}_low": a,
                f"{method}_{key}_high": b,
                f"{method}_{key}_high_fitted": fitted,
                f"{method}_{key}_residual": residual,
            })
    return summary, arrays


def plot_overlap(arrays, output_file):
    """Save measured channels and high-to-low affine residual after box averaging."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 7.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    bias = arrays["matched_bias_edges"]
    gate = arrays["matched_gate_edges"]
    extent = (gate[0], gate[-1], bias[0], bias[-1])
    fig.suptitle("Wong, устройство A. Сравнение на общей сетке")
    columns = ("Low", "High после подгонки масштаба и нуля", "Остаток low − high")
    for row, (key, units) in enumerate(zip(CHANNELS, ("dI/dV, нСм", "I, нА"))):
        low = arrays[f"matched_{key}_low"]
        high = arrays[f"matched_{key}_high_fitted"]
        residual = arrays[f"matched_{key}_residual"]
        vmin, vmax = np.quantile(np.concatenate((low.ravel(), high.ravel())), [0.01, 0.99])
        limit = max(float(np.quantile(np.abs(residual), 0.99)), np.finfo(float).eps)
        for col, image in enumerate((low, high, residual)):
            ax = axes[row, col]
            cmap, lower, upper = ("RdBu_r", -limit, limit) if col == 2 else ("viridis", vmin, vmax)
            artist = ax.imshow(image, extent=extent, origin="lower", aspect="auto",
                               interpolation="nearest", cmap=cmap, vmin=lower, vmax=upper)
            if row == 0:
                ax.set_title(columns[col], fontsize=10)
            if row == 1:
                ax.set_xlabel("Напряжение затвора, В")
            if col == 0:
                ax.set_ylabel("Напряжение смещения, мВ")
            if col > 0:
                color_axes = ax if col == 2 else axes[row, :2]
                fig.colorbar(artist, ax=color_axes, extend="both", label=units)
    fig.savefig(output_file, dpi=150)
