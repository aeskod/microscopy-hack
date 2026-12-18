"""Blocked predictions and in-sample shape diagnostics for Wong Fig. 1c."""

import numpy as np


def folds(nu, parts=6, gap=2):
    """Keep both signs of a filling in one fold, with a guard in 0.1 steps."""
    bins = np.rint(10 * np.abs(nu)).astype(int)
    if not np.allclose(bins, 10 * np.abs(nu)) or gap < 0 or parts < 2:
        raise ValueError("Expected a 0.1 grid, at least two folds and nonnegative gap")
    for block in np.array_split(np.unique(bins), parts):
        if not block.size:
            raise ValueError("Empty test fold")
        test = np.isin(bins, block)
        train = (bins < block.min() - gap) | (bins > block.max() + gap)
        if train.sum() < 3:
            raise ValueError("Too few training columns")
        yield train, test


def outer_slope(current, bias, start, end):
    """Average dI/dV in nS from two nA readings outside the target window."""
    if not (start < end and (end <= -45 or start >= 45)):
        raise ValueError("Current interval must be outside the measured target")
    a, b = (np.flatnonzero(bias == v) for v in (start, end))
    if a.size != 1 or b.size != 1:
        raise ValueError("Missing or ambiguous voltage")
    return (current[:, b.item()] - current[:, a.item()]) * (1000 / (end - start))


def centered(x):
    return x - x.mean(axis=-1, keepdims=True)


def positive_slope(x, y, axis):
    """Least squares through the origin. Constant centered rows get zero gain."""
    xy = np.sum(x * y, axis=axis, keepdims=True)
    xx = np.sum(x * x, axis=axis, keepdims=True)
    return np.divide(np.maximum(xy, 0), xx, out=np.zeros_like(xy), where=xx > 0)


def oracle_fit(templates, y):
    """One template for the map, separate nonnegative gain and level per filling."""
    x = centered(templates)
    pred = y.mean(axis=1, keepdims=True) + positive_slope(x, centered(y), -1) * x
    loss = np.sum((pred - y) ** 2, axis=(1, 2))
    i = int(loss.argmin())
    return i, float(loss[i]), pred[i]


class Fit:
    """Training-only projection on a fixed background plus one optional IPT map."""

    def __init__(self, y, train, design=None):
        self.train = train
        self.y = y[train]
        self.design = design
        if design is None:
            self.base = np.full_like(y, self.y.mean())
        else:
            # The same basis in filling, but independent coefficients at each bias.
            self.project = design @ np.linalg.pinv(design[train])
            self.base = self.project @ self.y
        self.resid = self.y - self.base[train]
        self.loss = np.inf
        self.prediction = None
        self.index = None

    def update(self, batch, profile):
        """Exact partial regression: residualize the template on the same basis."""
        train = self.train
        if self.design is None:
            x = batch - batch[:, train].mean(axis=(1, 2), keepdims=True)
        else:
            x = batch - self.project @ batch[:, train]
        xt = x[:, train]
        gain = positive_slope(xt, self.resid, (1, 2))
        loss = np.sum((self.resid - gain * xt) ** 2, axis=(1, 2))
        i = int(loss.argmin())
        if loss[i] < self.loss:
            self.loss = float(loss[i])
            self.index = (profile, i, float(gain[i, 0, 0]))
            self.prediction = self.base + gain[i] * x[i]


def summarize(y, prediction, nu, bias):
    """Additive error decomposition and preselected regions from experiment C."""
    e = y - prediction
    within = centered(e)
    out = {
        "rmse": np.sqrt(np.mean(e**2)),
        "r2": 1 - np.mean(e**2) / y.var(),
        "mean_mse": np.mean(e.mean(axis=1)**2),
        "shape_mse": np.mean(within**2),
        "shape_r2": 1 - np.mean(within**2) / np.mean(centered(y)**2),
    }
    for name, rows, cols in (
        ("H_plus", nu < -1, bias > 10), ("E_zero", nu > 1, abs(bias) <= 10),
    ):
        region = e[np.ix_(rows, cols)]
        out[name + "_residual"] = region.mean()
        out[name + "_rmse"] = np.sqrt(np.mean(region**2))
    return {key: float(value) for key, value in out.items()}


def shape_agreement(y, template, nu):
    """Order of two band averages is invariant under strictly positive affine gain."""
    results = {}
    for key, mask, signal, ref in (
        ("H_plus", nu < -1, (11, 24), (-10, 0)),
        ("E_zero", nu > 1, (-5, 5), (11, 24)),
    ):
        def contrast(values):
            def band(pair):
                lo, hi = pair
                return values[mask, lo + 36:hi + 37].mean(axis=1)
            return band(signal) - band(ref)
        a, b = contrast(y), contrast(template)
        results[key] = dict(n=int(mask.sum()), same_order=int((a*b > 0).sum()),
                            measured_median_ns=float(np.median(a)),
                            template_median_sign=int(np.sign(np.median(b))))
    return results
