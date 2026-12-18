"""Read the released IPT grid and simulate a Wong-like conductance map."""

import csv
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import qmc

V_CNP = 0.7
V_PER_NU = 9.48
T_K = 6.0
LOCKIN_RMS_MV = 1.0
KB_MEV_PER_K = 0.08617333
_ABSCISSA, _WEIGHTS = np.polynomial.hermite_e.hermegauss(5)
_WEIGHTS /= _WEIGHTS.sum()


@dataclass(frozen=True)
class GridPoint:
    name: str
    theta: float
    eps: float
    w0w1: float


@dataclass(frozen=True)
class Nuisance:
    cnp_shift_v: float = 0.0
    gate_scale: float = 1.0
    bias_offset_mv: float = 0.0
    bias_scale: float = 1.0
    tip_nu_per_mv: float = 0.0
    sigma_e_mv: float = 1.0
    sigma_nu: float = 0.045
    r_cf: float = 0.1


BOUNDS = (
    (-0.5, 0.5), (0.97, 1.03), (-1.5, 1.5), (0.96, 1.04),
    (-0.004, 0.004), (0, 3), (0, 0.12), (0.03, 0.3),
)
_SIGMAS = np.array([0, 0.75, 1.0, 1.5, 2.25, 3])


def hypotheses(power, seed):
    """Reference, apparatus-only anchor, then a nested scrambled Sobol design."""
    sampler = qmc.Sobol(d=len(BOUNDS), scramble=True, seed=seed)
    values = qmc.scale(sampler.random_base2(power), *np.asarray(BOUNDS).T)
    idx = [item.name for item in fields(Nuisance)].index("sigma_e_mv")
    values[:, idx] = _SIGMAS[abs(_SIGMAS - values[:, idx, None]).argmin(axis=1)]
    return [Nuisance(), Nuisance(sigma_e_mv=0, sigma_nu=0),
            *(Nuisance(*map(float, row)) for row in values)]


def mirror(nu, spectra):
    """Copy positive-filling rows to negative filling with reversed bias."""
    positive = nu > 0
    return (np.r_[-nu[positive][::-1], nu],
            np.concatenate([spectra[positive][::-1, ::-1], spectra]))


def nearest(nu, query):
    """Select the nearest converged row, breaking midpoint ties toward neutrality."""
    upper = np.clip(np.searchsorted(nu, query), 1, len(nu) - 1)
    lower = upper - 1
    midpoint = (nu[lower] + nu[upper]) / 2
    # Decimal grid points can differ from their computed midpoint by rounding.
    tied = np.abs(query - midpoint) <= 1e-12
    use_lower = np.where(tied, np.abs(nu[lower]) < np.abs(nu[upper]), query < midpoint)
    return np.where(use_lower, lower, upper)


def broadening_kernel(dw, sigma_e_mv):
    """Thermal Fermi derivative convolved with the lock-in and extra Gaussian."""
    kt = KB_MEV_PER_K * T_K
    peak = np.sqrt(2) * LOCKIN_RMS_MV
    offsets = np.arange(-int(np.ceil(max(12 * kt, peak, 5 * sigma_e_mv) / dw)),
                        int(np.ceil(max(12 * kt, peak, 5 * sigma_e_mv) / dw)) + 1) * dw
    thermal = 1 / np.cosh(offsets / (2 * kt)) ** 2
    lockin = np.sqrt(np.maximum(peak ** 2 - offsets ** 2, 0))
    kernel = np.convolve(thermal / thermal.sum(), lockin / lockin.sum())
    if sigma_e_mv > 0:
        gauss = np.exp(-0.5 * (offsets / sigma_e_mv) ** 2)
        kernel = np.convolve(kernel, gauss / gauss.sum())
    return kernel / kernel.sum()


@dataclass
class TheoryGrid:
    points: tuple[GridPoint, ...]
    w: np.ndarray
    nu: np.ndarray
    af: np.ndarray
    ac: np.ndarray
    present: np.ndarray
    files: tuple[Path, ...]
    _cache: dict = field(default_factory=dict, init=False, repr=False)

    def common_subgrid(self):
        """Indices at which each (theta, eps) has all three w0/w1 values."""
        counts = {}
        for point in self.points:
            counts.setdefault((point.theta, point.eps), set()).add(point.w0w1)
        ratios = {point.w0w1 for point in self.points}
        return np.array([i for i, point in enumerate(self.points)
                         if counts[point.theta, point.eps] == ratios])

    def blurred(self, sigma_e_mv, model):
        if model is None and sigma_e_mv in self._cache:
            return self._cache[sigma_e_mv]
        subset = slice(None) if model is None else slice(model, model + 1)
        kernel = broadening_kernel(self.w[1] - self.w[0], sigma_e_mv)[None, None, :]
        result = tuple(fftconvolve(values[subset], kernel, mode="same", axes=-1)
                       .astype(np.float32) for values in (self.af, self.ac))
        if model is None:
            self._cache[sigma_e_mv] = result
        return result


def load_theory(root, *, energy_limit=80.0):
    """Load the 86 indexed maps within a symmetric energy limit in meV."""
    if not np.isfinite(energy_limit) or energy_limit < 0.25:
        raise ValueError("The energy limit must be finite and at least 0.25 meV")
    base = root / "theory" / "ipt"
    index = base / "index.csv"
    with index.open(newline="") as file:
        rows = list(csv.DictReader(file))
    nu = np.arange(-40, 41) / 10
    points, af_all, ac_all, presence, paths = [], [], [], [], [index]
    w = None
    for row in rows:
        point = GridPoint(row["name"], float(row["theta"]), float(row["eps"]),
                          float(row["w0w1"]))
        if float(row["T_K"]) != 11.6 or float(row["xi_nm"]) != 10:
            raise ValueError(f"Unexpected temperature or gate distance in {point.name}")
        path = base / f"{point.name}.npz"
        with np.load(path, allow_pickle=False) as source:
            energy = source["w"]
            positive = source["nu"]
            take = np.abs(energy) <= energy_limit
            if w is None:
                if not np.allclose(energy, -energy[::-1]) or not np.allclose(np.diff(energy), 0.25):
                    raise ValueError("Expected a symmetric 0.25 meV frequency grid")
                if energy_limit > energy[-1]:
                    raise ValueError("The energy limit exceeds the published grid")
                w = energy[take]
            if not np.array_equal(w, energy[take]):
                raise ValueError(f"Inconsistent energy grid in {path}")
            nominal = np.rint(positive * 10).astype(int)
            if (nominal[0] != 0 or nominal[-1] > 40 or np.any(np.diff(nominal) < 1)
                    or np.max(np.abs(positive - nominal / 10)) > 0.00011):
                raise ValueError(f"Unexpected filling grid in {path}")
            ns, af = mirror(nominal, source["A_f"][:, take])
            _, ac = mirror(nominal, source["A_c"][:, take])
        slots = ns + 40
        found = np.zeros(nu.size, dtype=bool)
        found[slots] = True
        presence.append(found)
        for out, values in ((af_all, af), (ac_all, ac)):
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite spectrum in {path}")
            expanded = np.zeros((nu.size, w.size), dtype=np.float32)
            expanded[slots] = values
            out.append(expanded)
        points.append(point)
        paths.append(path)
    if len(points) != 86 or len(set(points)) != 86:
        raise ValueError("Expected 86 distinct official theory points")
    return TheoryGrid(tuple(points), w, nu, np.stack(af_all), np.stack(ac_all),
                      np.stack(presence), tuple(paths))


def filling_queries(nu, bias, nuisance):
    gate = nu[:, None] / nuisance.gate_scale
    tip = nuisance.tip_nu_per_mv * bias[None, :]
    centers = gate - nuisance.cnp_shift_v / (V_PER_NU * nuisance.gate_scale) + tip
    if nuisance.sigma_nu == 0:
        return centers[None, :, :], np.ones(1)
    return (centers[None, :, :] + nuisance.sigma_nu * _ABSCISSA[:, None, None], _WEIGHTS)


def render(theory, nu, bias, nuisance, *, model=None, method="nearest", omit_18=False):
    """Evaluate template(s) as (model, nominal filling, measured bias)."""
    if method != "nearest":
        raise ValueError("Only nearest-converged-row sampling is supported")
    energy = (bias - nuisance.bias_offset_mv) / nuisance.bias_scale
    position = (energy - theory.w[0]) / (theory.w[1] - theory.w[0])
    lower = position.astype(int)
    if np.any(position < 0) or np.any(lower >= theory.w.size - 1):
        raise ValueError("Bias outside the padded theory grid")
    frac = (position - lower).astype(np.float32)
    af, ac = theory.blurred(nuisance.sigma_e_mv, model)
    spectrum = af + nuisance.r_cf * ac
    spectrum = spectrum[:, :, lower] * (1 - frac) + spectrum[:, :, lower + 1] * frac
    spectra = np.zeros((spectrum.shape[0], nu.size, bias.size), dtype=np.float32)
    coords, weights = filling_queries(nu, bias, nuisance)
    indices = np.arange(bias.size)[None, None, :]
    masks = theory.present if model is None else theory.present[model:model + 1]
    available = masks & (np.abs(theory.nu) != 1.8) if omit_18 else masks
    patterns, assignment = np.unique(available, axis=0, return_inverse=True)
    for i, present in enumerate(patterns):
        slots = np.flatnonzero(present)
        choose = slots[nearest(theory.nu[slots], coords)]
        selected = np.flatnonzero(assignment == i)
        samples = spectrum[selected[:, None, None, None], choose[None, :, :, :],
                           indices[None, :, :, :]]
        spectra[selected] = np.einsum("gb,mgfb->mfb", weights[:, None].astype(np.float32),
                                      samples, optimize=False)
    return spectra


def mask_18(theory, nu, bias, profiles):
    """True only where none of the nuisance designs can select ±1.8."""
    touches = np.zeros((nu.size, bias.size), dtype=bool)
    for target in (-1.8, 1.8):
        slot = np.flatnonzero(theory.nu == target)[0]
        bounds = []
        for mask in theory.present[theory.present[:, slot]]:
            rows = theory.nu[mask]
            idx = np.flatnonzero(rows == target)[0]
            bounds.append(((rows[idx - 1] + target) / 2,
                           (rows[idx + 1] + target) / 2))
        left = min(item[0] for item in bounds)
        right = max(item[1] for item in bounds)
        for nuisance in profiles:
            coords, _ = filling_queries(nu, bias, nuisance)
            touches |= np.any((coords >= left - 1e-12) & (coords <= right + 1e-12), axis=0)
    return ~touches


def model_normalized(values, bias):
    """Divide modeled dI/dV by I/V with I integrated from zero bias."""
    zero = np.flatnonzero(bias == 0)
    if zero.size != 1:
        raise ValueError("The bias grid must contain zero exactly")
    cumulative = np.cumsum((values[..., 1:] + values[..., :-1]) * (np.diff(bias) / 2),
                           axis=-1)
    integrated = np.concatenate([np.zeros_like(values[..., :1]), cumulative], axis=-1)
    integrated -= integrated[..., zero].copy()
    result = np.ones_like(values)
    np.divide(values * bias, integrated, out=result, where=np.abs(integrated) > 1e-12)
    return result
