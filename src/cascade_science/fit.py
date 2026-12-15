"""Profile the positive gain and offset on the fixed grid of measured pixels."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

from .forward import V_CNP, V_PER_NU


def wong_on_grid(source, nu, bias):
    """Match sampling pitches approximately, then interpolate both STM channels."""
    gate = source["gate"]
    v = source["bias"]
    targets = np.meshgrid(bias, V_CNP + V_PER_NU * nu, indexing="xy")
    # Model sample spacing as box variance, distinct from the lock-in resolution.
    step = np.array([np.median(np.diff(v)), np.median(np.diff(gate))])
    target_pitch = np.array([1.0, 1.0])
    smoothing = np.sqrt(np.maximum(target_pitch**2 - step**2, 0) / 12) / step
    result = {}
    for key in ("didv", "current"):
        field = gaussian_filter(source[key], smoothing, mode="nearest")
        interpolator = RegularGridInterpolator((v, gate), field, bounds_error=False)
        result[key] = interpolator(tuple(targets))
    return result


def measured_normalized(values, bias):
    """Wong Fig. 1d statistic with measured zero-current offset removed."""
    current = values["current"] - values["current"][:, bias == 0]
    valid = (np.abs(bias) >= 4) & (np.abs(current) >= 0.01) & (current * bias > 0)
    out = np.full_like(current, np.nan)
    np.divide(values["didv"] * bias, 1e3 * current, out=out, where=valid)
    return out


def unit_rows(values):
    """Center and standardize flattened maps for positive-affine least squares."""
    data = np.asarray(values, dtype=np.float32).copy()
    data -= data.mean(axis=-1, keepdims=True, dtype=np.float64).astype(np.float32)
    scale = np.linalg.norm(data, axis=-1, keepdims=True)
    np.divide(data, scale, out=data, where=scale > 0)
    return data


def score_against(unit_x, unit_y):
    """SSE / SSE of a constant on held-fixed pixels, with positive gain."""
    correlations = np.clip(unit_x @ unit_y.T, 0, 1)
    return 1.0 - correlations**2


def affine_fit(x, y):
    x0, y0 = x - x.mean(), y - y.mean()
    var = np.dot(x0, x0)
    gain = max(float(np.dot(x0, y0) / var), 0.0) if var > 0 else 0.0
    return gain, float(y.mean() - gain * x.mean())


def errors(y, predicted):
    rmse = float(np.sqrt(np.mean((y - predicted) ** 2)))
    std = float(np.std(y))
    return {"pixels": int(y.size), "rmse": rmse, "nrmse": rmse / std,
            "bias": float(np.mean(y - predicted))}


class Profile:
    """Best evaluated nuisance design for every point on the official grid."""
    def __init__(self, target, mask, n_models, n_profiles):
        if np.any(~np.isfinite(target[mask])) or mask.sum() < 3:
            raise ValueError("Fit mask must select a finite, nonempty measured area")
        self.target = target
        self.mask = mask
        self.unit_y = unit_rows(target[mask][None, :])
        self.scores = np.empty((n_profiles, n_models), dtype=np.float32)

    def update(self, index, templates):
        self.scores[index] = score_against(unit_rows(templates[:, self.mask]), self.unit_y)[:, 0]

    def best(self, limit=None):
        rows = self.scores[:limit]
        return rows.min(axis=0), rows.argmin(axis=0)


class BlockReweight:
    """Reprofile all candidates under contiguous filling-block multipliers."""
    def __init__(self, target, mask, nu, width, rng, n_draws, n_models):
        slots = np.rint(nu * 10).astype(int)
        block = (slots + width // 2) // width
        self.blocks = [mask & (block[:, None] == k) for k in np.unique(block)]
        self.blocks = [part for part in self.blocks if part.any()]
        self.y = [target[part] for part in self.blocks]
        self.weights = rng.exponential(size=(len(self.blocks), n_draws))
        self.n = np.array([part.sum() for part in self.blocks]) @ self.weights
        self.ys = np.array([y.sum() for y in self.y]) @ self.weights
        self.yvar = (np.array([y @ y for y in self.y]) @ self.weights
                     - self.ys**2 / self.n)
        self.best = np.ones((n_models, n_draws))

    def update(self, templates):
        sums, squares, crosses = [], [], []
        for mask, y in zip(self.blocks, self.y):
            x = templates[:, mask]
            sums.append(x.sum(axis=1, dtype=np.float64))
            squares.append(np.einsum("ij,ij->i", x, x, dtype=np.float64))
            crosses.append(x @ y)
        xs = np.asarray(sums).T @ self.weights
        cov = np.asarray(crosses).T @ self.weights - xs * self.ys / self.n
        vx = np.asarray(squares).T @ self.weights - xs**2 / self.n
        squared_correlation = np.clip(np.maximum(cov, 0)**2 / (vx * self.yvar), 0, 1)
        np.minimum(self.best, 1 - squared_correlation, out=self.best)
