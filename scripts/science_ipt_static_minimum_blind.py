"""Independent canonical minimum for Zhang's static two-sector model."""

import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from math import comb
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import expit, logsumexp


KB = 0.08617333262
U = 23.095
L = 4 * np.pi * 60 * 2**2 * 0.0067
W_MEAN = (17.41 + 20.12) / 2
W_DIFF = (17.41 - 20.12) / 2
RADIUS = 2 * (4 * np.pi / (3 * 2.46)) * np.sin(np.deg2rad(1.05) / 2)
AREA = 1.5 * np.sqrt(3) * RADIUS**2
FILLS = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1, 2, 3, 4]
TEMPS = [11.40675, 40.75045]
D_SPLIT = np.array([1, 1, -1, -1], dtype=float)
Q_PLUS, Q_MINUS = np.indices((5, 5)).reshape(2, 25)
Q_ATOM = Q_PLUS + Q_MINUS - 4
LOG_G = np.log([comb(4, p) * comb(4, m) for p, m in zip(Q_PLUS, Q_MINUS)])
ROOT_TOL = 2e-12


def hex_rule(order):
    """Integrate uniform area using six affine triangles with a Duffy map."""
    q, w = leggauss(order)
    u, v = np.meshgrid((q + 1) / 2, (q + 1) / 2, indexing="ij")
    duv = (np.outer(w, w) / 4 * u).ravel()
    angles = np.pi / 2 + np.arange(6) * np.pi / 3
    vertices = RADIUS * np.column_stack((np.cos(angles), np.sin(angles)))
    end = np.roll(vertices, -1, axis=0)
    points = u[None, :, :, None] * (
        (1 - v[None, :, :, None]) * vertices[:, None, None, :]
        + v[None, :, :, None] * end[:, None, None, :]
    )
    area_weights = np.tile(duv, 6) * AREA / 3
    return points.reshape(-1, 2), area_weights


def band_matrix(k, strain, valley=1):
    sigma_x = np.array([[0, 1], [1, 0]])
    sigma_y = np.array([[0, -1j], [1j, 0]])
    plus, minus = -0.42 * strain, -0.58 * strain
    deformation = valley * minus * sigma_y
    off = -2050 * np.broadcast_to(deformation, (len(k), 2, 2)).copy()
    kx, ky = k.T
    off[:, 0, 0] += -4303 * (valley * kx + 1j * ky)
    off[:, 1, 1] += -4303 * (valley * kx - 1j * ky)
    h = np.empty((len(k), 4, 4), dtype=complex)
    h[:, :2, :2] = -8750 * deformation
    h[:, 2:, 2:] = 3.697 * sigma_x - 4580 * valley * plus * sigma_y
    h[:, :2, 2:] = off
    h[:, 2:, :2] = off.swapaxes(1, 2).conj()
    return h


def atom(x, t, levels):
    if abs(x) == 4:
        return U * 8, 0., np.copysign(np.inf, x), 0.

    def distribution(mu):
        log_weight = LOG_G - (levels - mu * Q_ATOM) / t
        partition = logsumexp(log_weight)
        return np.exp(log_weight - partition), partition

    mu = brentq(lambda m: distribution(m)[0] @ Q_ATOM - x, -400, 400, xtol=ROOT_TOL)
    p, ln_z = distribution(mu)
    entropy = ln_z + (p @ levels - mu * x) / t
    variance = p @ (Q_ATOM - x)**2
    return mu * x - t * ln_z, entropy, mu, variance


@dataclass(frozen=True)
class State:
    x: float
    y: float
    mu: float
    f: float
    entropy: float
    s_f: float
    s_c: float
    mu_f: float
    c_field: float
    susceptibility: float
    variance: float
    d_f_dx: float
    trace_energy_error: float
    y_a: float
    y_b: float


class Model:
    def __init__(self, order, strain=0.001):
        points, area_weights = hex_rule(order)
        self.area_weights = area_weights
        self.weights = 4 * area_weights / AREA
        self.matrix = band_matrix(points, strain)
        split = 4380 * 0.58 * strain
        self.levels = U / 2 * Q_ATOM**2 + split * (Q_PLUS - Q_MINUS)
        inversion = np.tile([1, -1], 2)
        assert np.max(abs(self.matrix - self.matrix.swapaxes(1, 2).conj())) < 1e-12
        assert np.max(abs(self.matrix.conj() - band_matrix(-points, strain, -1))) < 1e-12
        assert np.max(abs(self.matrix * np.outer(inversion, inversion) + band_matrix(-points, strain))) < 1e-12
        assert abs(self.weights.sum() * 4 - 16) < 1e-12
        assert abs(area_weights @ np.sum(points**2, axis=1) / AREA - 5 * RADIUS**2 / 12) < 1e-16
        self.spectrum = lru_cache(maxsize=128)(self._spectrum)

    def _spectrum(self, x):
        energies, vectors = np.linalg.eigh(self.matrix + np.diag(W_DIFF * x * D_SPLIT))
        spinor_charge_a = np.sum(abs(vectors[:, :2, :])**2, axis=1)
        return energies, spinor_charge_a

    def state(self, nu, x, t):
        y = nu - x
        atom_f, s_f, mu_f, variance = atom(x, t, self.levels)
        if abs(y) == 8:
            return State(x, y, np.copysign(np.inf, y), atom_f + W_MEAN*x*y + L*y*y/2,
                         s_f, s_f, 0., mu_f, np.copysign(np.inf, y), 0., variance,
                         -np.copysign(np.inf, y), 0., y/2, y/2)

        bands, projector_a = self.spectrum(x)

        def occupancy(field):
            return expit((field - bands) / t)

        field = brentq(lambda m: self.weights @ occupancy(m).sum(axis=1) - 8 - y,
                        float(bands.min() - 60*t), float(bands.max() + 60*t), xtol=ROOT_TOL)
        signed = (field - bands) / t
        p = expit(signed)
        centered = p - 0.5
        y_a = self.weights @ (projector_a * centered).sum(axis=1)
        y_b = self.weights @ ((1 - projector_a) * centered).sum(axis=1)
        assert abs(y_a + y_b - y) < 2e-11
        susceptibility = self.weights @ (p * expit(-signed)).sum(axis=1) / t
        s_c = self.weights @ (
            np.logaddexp(0, -abs(signed)) + abs(signed) * expit(-abs(signed))
        ).sum(axis=1)
        grand = -t * (self.weights @ np.logaddexp(signed / 2, -signed / 2).sum(axis=1))
        c_f = grand + field * y
        trace_check = c_f - self.weights @ (bands * centered).sum(axis=1) + t * s_c
        mu = field + W_MEAN * x + L * y
        d_f_dx = mu_f + W_MEAN * y + W_DIFF * (y_a - y_b) - mu
        f = atom_f + c_f + W_MEAN * x * y + L * y**2 / 2
        return State(x, y, mu, f, s_f + s_c, s_f, s_c, mu_f, field, susceptibility,
                     variance, d_f_dx, trace_check, y_a, y_b)

    def minimum(self, nu, temperature):
        t = KB * temperature
        llim, rlim = max(-4, nu - 8), min(4, nu + 8)
        epsilon = 1e-8

        @lru_cache(maxsize=None)
        def state(x):
            return self.state(nu, x, t)

        # Global F'' >= -softening. Charge response and local variance give
        # a sharper bound around every possible stationary point.
        d = abs(W_DIFF)
        softening = 2 * W_MEAN - L + 2 * d + 4 * d**2 / t
        left, right = state(llim + epsilon), state(rlim - epsilon)
        assert left.d_f_dx < -softening * epsilon and right.d_f_dx > softening * epsilon
        segments = [(left, right)]
        stationary = []
        certified_intervals = 2
        while segments:
            a, b = segments.pop()
            width = b.x - a.x
            if a.d_f_dx > softening * width or b.d_f_dx < -softening * width:
                certified_intervals += 1
                continue
            field_swing = abs(b.c_field - a.c_field) + 3 * d * width
            chi_part = np.exp(-field_swing / t) / a.susceptibility
            atom_part = t * np.exp(-16 * abs(b.mu_f - a.mu_f) / t) / a.variance
            curvature_lower = chi_part + atom_part - softening
            if curvature_lower > 0:
                certified_intervals += 1
                if a.d_f_dx <= 0 <= b.d_f_dx:
                    root = brentq(lambda x: state(x).d_f_dx, a.x, b.x, xtol=ROOT_TOL)
                    stationary.append((state(root), curvature_lower, a.x, b.x))
                continue
            assert width > 1e-9, (nu, temperature, a, b)
            middle = state((a.x + b.x) / 2)
            segments.extend([(a, middle), (middle, b)])

        boundary = [state(llim), state(rlim)]
        candidates = [entry[0] for entry in stationary] + boundary
        selected = min(candidates, key=lambda solved: solved.f)
        assert np.isfinite(selected.mu) and abs(selected.d_f_dx) < 1e-8
        assert abs(selected.trace_energy_error) < 1e-10
        return {
            **asdict(selected),
            "stationary": [{"x": s.x, "f": s.f, "curvature_lower": c, "a": a, "b": b}
                           for s, c, a, b in stationary],
            "boundary_f": [s.f for s in boundary],
            "certified_intervals": certified_intervals,
        }


def measure_shape(potential, fillings=FILLS):
    delta = {str(nu): hot - cold for nu, hot, cold in zip(fillings, potential[1], potential[0], strict=True)}
    return {"delta": delta, "k": delta["0.1"] - 2*delta["0.3"] + delta["0.5"],
            "delta_07": delta["0.7"]}


def experiment(workbook_path):
    with ZipFile(workbook_path) as workbook:
        spread = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    rows = np.array([[float(cell.findtext("{*}v")) for cell in row]
                     for row in spread.findall(".//{*}row")])
    fillings = np.asarray(FILLS)
    potentials = {"linear": [], "pchip": []}
    details = []
    for temperature in TEMPS:
        nu, _, inverse_comp = rows[rows[:, 1] == temperature].T
        order = np.argsort(nu)
        nu, inverse_comp = nu[order], inverse_comp[order] * 0.67
        assert np.all(np.diff(nu) > 0) and nu[0] < 0 and nu[-1] > 4
        # Integrate piecewise line segments exactly, including the initial and
        # final partial segments. Also integrate the shape-preserving cubic.
        grid = np.unique(np.r_[nu, fillings])
        linear = np.interp(grid, nu, inverse_comp)
        integrated = np.r_[0., np.cumsum(np.diff(grid) * (linear[1:] + linear[:-1]) / 2)]
        values = integrated[np.searchsorted(grid, fillings)]
        potentials["linear"].append((values - values[0]).tolist())
        integral = PchipInterpolator(nu, inverse_comp).antiderivative()
        potentials["pchip"].append((integral(fillings) - integral(0)).tolist())
        details.append({"temperature": temperature, "points": len(nu), "min": nu[0], "max": nu[-1]})
    return {"metadata": details, "potentials": potentials,
            "shape": {method: measure_shape(data) for method, data in potentials.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[12, 20, 32, 44, 56])
    parser.add_argument("--workbook", type=Path)
    args = parser.parse_args()
    result = {"geometry": {"radius": RADIUS, "area": AREA}, "l": L, "runs": {}}
    if args.workbook is not None:
        result["experiment"] = experiment(args.workbook)
        print(f"experiment {result['experiment']['shape']}", flush=True)
    for order in args.orders:
        model = Model(order)
        runs = [[model.minimum(nu, temperature) for nu in FILLS] for temperature in TEMPS]
        potential = [[state["mu"] - run[0]["mu"] - L*nu for nu, state in zip(FILLS, run)] for run in runs]
        result["runs"][order] = {"order": order, "temperatures": TEMPS, "fillings": FILLS,
                                "runs": runs, "potential": potential, "shape": measure_shape(potential)}
        print(f"order={order} {result['runs'][order]['shape']}", flush=True)
        model.spectrum.cache_clear()

    model = Model(args.orders[-1])
    atom_reference = [[atom(nu, KB*t, model.levels)[2] for nu in FILLS[:-1]] for t in TEMPS]
    result["isolated_atom"] = measure_shape(atom_reference, FILLS[:-1])
    print(f"isolated atom {result['isolated_atom']}", flush=True)
    checks = []
    step_nu, step_t = 1e-4, 0.005
    for temperature in TEMPS:
        for nu in [0.3, 0.7, 1, 3]:
            middle = model.minimum(nu, temperature)
            more = model.minimum(nu + step_nu, temperature)
            less = model.minimum(nu - step_nu, temperature)
            hot = model.minimum(nu, temperature + step_t)
            cold = model.minimum(nu, temperature - step_t)
            reflected = model.minimum(-nu, temperature)
            checks.append({
                "temperature": temperature, "nu": nu,
                "mu_error": (more["f"] - less["f"]) / (2*step_nu) - middle["mu"],
                "s_error": (cold["f"] - hot["f"]) / (2*step_t*KB) - middle["entropy"],
                "maxwell_error": (hot["mu"] - cold["mu"]) / (2*step_t)
                                 + KB*(more["entropy"] - less["entropy"]) / (2*step_nu),
                "reflection_x": reflected["x"] + middle["x"],
                "reflection_mu": reflected["mu"] + middle["mu"],
            })
    result["checks"] = checks
    model.spectrum.cache_clear()
    unstrained = Model(min(32, args.orders[-1]), strain=0.)
    first_step = FILLS[:7]
    unstrained_potential = [[unstrained.minimum(nu, t)["mu"] for nu in first_step] for t in TEMPS]
    result["unstrained"] = measure_shape(unstrained_potential, first_step)
    print(f"unstrained {result['unstrained']}", flush=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
