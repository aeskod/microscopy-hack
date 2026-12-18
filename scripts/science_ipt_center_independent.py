"""Certify a rational estimate of -beta*G_f(beta/2)/pi from held-out CT-HYB."""

import argparse
import csv
import hashlib
import json
import warnings
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.stats import t as student


GRID_TOL = 1e-5
PI_LO = Decimal("3.141592653589793238462643383279502884197")
PI_HI = Decimal("3.141592653589793238462643383279502884198")
DOWN = Context(prec=40, rounding=ROUND_FLOOR)
UP = Context(prec=40, rounding=ROUND_CEILING)
NEAREST = Context(prec=40)
ONE = Decimal(1)
QUARTER = Decimal("0.25")
PHYSICAL_FIELDS = ("model", "length", "size", "beta", "gamma", "parameters", "source_sha256",
                   "convention", "radial_order", "reduced")


def thermal_kernel(x):
    q = np.exp(-np.abs(x))
    return q / (1 + q * q)


def fit_filter(n, grid_tol=GRID_TOL):
    """Minimize L1 gain subject to two-sided rational kernel constraints."""
    if n not in (32, 48) or not 1e-7 <= grid_tol <= 1e-4:
        raise ValueError("Expected 32 or 48 frequencies and grid tolerance in [1e-7, 1e-4]")
    p = np.pi * (np.arange(n) + .5)
    x = np.r_[0., np.geomspace(1e-4, 1e5, 1300)]
    design = p / (p * p + x[:, None]**2)
    target = thermal_kernel(x)
    scale = 1e5
    with warnings.catch_warnings():
        # SciPy forwards this HiGHS option, which enforces one solver thread.
        warnings.filterwarnings("ignore", message=r"Unrecognized options detected: .*threads", category=OptimizeWarning)
        fit = linprog(np.ones(2*n), A_ub=scale*np.block([[design, -design], [-design, design]]),
                      b_ub=scale*np.r_[target + grid_tol, grid_tol - target],
                      method="highs-ds", options={"threads": 1})
    if not fit.success:
        raise ArithmeticError(f"Rational filter fit failed: {fit.message}")
    return fit.x[:n] - fit.x[n:]


def _kernel_interval(x):
    """Enclose exp(-x)/(1+exp(-2*x)) using correctly rounded Decimal.exp."""
    q = NEAREST.exp(x.copy_negate())
    lo, hi = DOWN.next_minus(q), UP.next_plus(q)
    return (DOWN.divide(lo, UP.add(ONE, UP.multiply(hi, hi))),
            UP.divide(hi, DOWN.add(ONE, DOWN.multiply(lo, lo))))


def certify_filter(weights):
    """Enclose sup |h - sum_n a_n r_n| for all nonnegative x, including both tails."""
    terms = []
    curvature, left_sum, right_sum = ONE, QUARTER, Decimal(0)
    for n, weight in enumerate(weights):
        if not np.isfinite(weight):
            raise ValueError("Nonfinite filter coefficient")
        if not weight:
            continue
        a = Decimal.from_float(float(weight))
        index = Decimal(n) + Decimal("0.5")
        p_lo, p_hi = DOWN.multiply(index, PI_LO), UP.multiply(index, PI_HI)
        p2_lo, p2_hi = DOWN.multiply(p_lo, p_lo), UP.multiply(p_hi, p_hi)
        terms.append((a, p_lo, p_hi, p2_lo, p2_hi))
        mass = a.copy_abs()
        curvature = UP.add(curvature, UP.divide(mass, p_lo))
        left_sum = UP.add(left_sum, UP.divide(mass, DOWN.multiply(p_lo, p2_lo)))
        right_sum = UP.add(right_sum, UP.multiply(mass, p_hi))

    def residual_bound(x):
        h_lo, h_hi = _kernel_interval(x)
        lo, hi = Decimal(0), Decimal(0)
        x2_lo, x2_hi = DOWN.multiply(x, x), UP.multiply(x, x)
        for a, p_lo, p_hi, p2_lo, p2_hi in terms:
            r_lo = DOWN.divide(p_lo, UP.add(p2_hi, x2_hi))
            r_hi = UP.divide(p_hi, DOWN.add(p2_lo, x2_lo))
            if a < 0:
                r_lo, r_hi = r_hi, r_lo
            lo = DOWN.add(lo, DOWN.multiply(a, r_lo))
            hi = UP.add(hi, UP.multiply(a, r_hi))
        return max(UP.subtract(h_hi, lo), UP.subtract(hi, h_lo))

    grid = [Decimal.from_float(float(x)) for x in np.geomspace(1e-4, 1e5, 20001)]
    width = max(UP.divide(UP.subtract(hi, lo), lo) for lo, hi in zip(grid, grid[1:]))
    interpolation = UP.divide(UP.multiply(curvature, UP.multiply(width, width)), Decimal(8))
    sampled = max(map(residual_bound, grid))
    left = UP.add(residual_bound(Decimal(0)), UP.multiply(left_sum, UP.multiply(grid[0], grid[0])))
    right = UP.add(_kernel_interval(grid[-1])[1], UP.divide(right_sum, DOWN.multiply(grid[-1], grid[-1])))
    bounds = dict(sampled=sampled, interpolation=interpolation, left=left, right=right,
                  total=max(UP.add(sampled, interpolation), left, right))
    return {key: float(np.nextafter(float(value), np.inf)) for key, value in bounds.items()}


def center_estimate(green, weights):
    """Estimate the one-component observable, with frequencies on the final axis."""
    green = np.asarray(green)
    if green.ndim < 1 or green.shape[-1] < len(weights) or not np.iscomplexobj(green):
        raise ValueError("Expected complex Green function with sufficient frequencies")
    selected = green[..., :len(weights)]
    if not np.isfinite(selected).all():
        raise ValueError("Nonfinite Green function")
    return -(2 / np.pi) * (selected.imag @ weights)


def certified_bias(beta, certificate):
    upper = UP.divide(UP.multiply(Decimal.from_float(beta), Decimal.from_float(certificate["total"])), PI_LO)
    return float(np.nextafter(float(upper), np.inf))


def pole_controls(weights, beta):
    """Single-pole stress sweep and asymmetric normalized pole mixtures."""
    poles = np.r_[0., np.geomspace(1e-6, 1e6, 4000)] * (2 / beta)
    frequencies = (2*np.arange(len(weights)) + 1) * (np.pi / beta)
    green = 1 / (1j*frequencies - poles[:, None])
    exact = (beta / np.pi) * thermal_kernel(beta * poles / 2)
    estimate = center_estimate(green, weights)
    worst = int(abs(estimate - exact).argmax())
    records = dict(worst_pole_error=float(abs(estimate[worst] - exact[worst])),
                   worst_pole_energy_mev=float(poles[worst]),
                   alternating_max_error=float(abs(center_estimate(green, (-1.)**np.arange(len(weights))) - exact).max()),
                   mixtures=[])
    for energies, masses in (([-4., 0., 2.], [.17, .29, .54]), ([-1e6, -6., 1., 125.], [.11, .39, .08, .42])):
        q, e = np.array(masses), np.array(energies)
        g = q @ (1 / (1j*frequencies - e[:, None]))
        records["mixtures"].append(dict(poles_mev=energies, masses=masses,
                                         exact=float(beta/np.pi * (q @ thermal_kernel(beta*e/2))),
                                         estimate=float(center_estimate(g, weights))))
    return records


def _sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _se(values):
    return float(values.std(ddof=1) / np.sqrt(values.size))


def finished_run(folder, filters, certificates):
    """Read only complete held-out samples and verify that the input bath was fixed."""
    meta, steps_path = folder / "run.json", folder / "steps.csv"
    config = json.loads(meta.read_text())
    run = config["settings"]
    physical = run["settings"]
    beta, frequencies = float(physical["beta"]), int(run["frequencies"])
    verify, start = int(run["verify"]), int(run["steps"])
    if not np.isfinite(beta) or beta <= 0 or frequencies < min(filters) or min(verify, int(run["chains"])) < 2:
        raise ValueError(f"Incompatible metadata in {meta}")
    with steps_path.open() as source:
        held = [row for row in csv.DictReader(source) if row["held_out"] == "True"]
    if [int(row["step"]) for row in held] != list(range(start, start + verify)):
        raise ValueError(f"Missing or duplicate held-out steps in {steps_path}")

    projections = {n: [] for n in filters if n <= frequencies}
    inputs, frozen = [], None
    for row in held:
        step = int(row["step"])
        path = folder / f"step_{step:03d}.npz"
        with np.load(path, allow_pickle=False) as archive:
            green = archive["green"]
            baths = tuple(hashlib.sha256(archive[key].tobytes()).hexdigest()
                          for key in ("bath_in", "delta_in", "mu_f_in", "mu_c_in"))
            nu = float(archive["nu"])
        expected = (int(run["chains"]), int(run["blocks"]), frequencies)
        if green.shape != expected or not np.isfinite(green).all() or (frozen is not None and frozen != baths):
            raise ValueError(f"Invalid held-out data or changed frozen input in {path}")
        frozen = baths
        chains = green.mean(axis=1)
        g0 = complex(float(row["g0_re"]), float(row["g0_im"]))
        if not np.isclose(chains.mean(axis=0)[0], g0, rtol=1e-12, atol=1e-14) or nu != float(run["nu"]):
            raise ValueError(f"Held-out metadata do not match {path}")
        for n, values in projections.items():
            values.append(center_estimate(chains, filters[n]))
        inputs.append(dict(path=str(path), sha256=_sha(path)))

    def stats(weights):
        values = np.array(weights)
        means = values.mean(axis=1)
        return dict(estimate=float(means.mean()), se_steps=_se(means), se_chains=_se(values),
                    step_mean=means.tolist(), chain_count=values.size)

    results = {n: dict(**stats(values), bias_bound=certified_bias(beta, certificates[n]))
               for n, values in projections.items()}
    if 32 in projections and 48 in projections:
        results["paired_48_minus_32"] = stats(np.array(projections[48]) - projections[32])
    return dict(folder=str(folder), beta=beta, seed=run["seed"], held_seed_start=int(run["seed"]) + start,
                frequencies=frequencies,
                model=physical["model"], physical=physical, revision=config.get("revision"),
                data=config.get("data"), ct_source=config.get("source"), frozen_sha256=list(frozen),
                meta_sha256=_sha(meta), steps_sha256=_sha(steps_path), inputs=inputs, results=results)


def contrasts(runs, filters):
    """Compare independent high/low steps only for numerically identical settings."""
    out = []
    for (root, name), high in runs.items():
        if not name.endswith("_high"):
            continue
        low = runs.get((root, name.removesuffix("_high") + "_low"))
        if low is None:
            continue
        counts = [len(r["inputs"]) for r in (high, low)]
        seeds = [range(r["held_seed_start"], r["held_seed_start"] + count) for r, count in zip((high, low), counts)]
        if (any(high["physical"].get(key) != low["physical"].get(key) for key in PHYSICAL_FIELDS)
                or set(seeds[0]).intersection(seeds[1])):
            raise ValueError(f"Incomparable high/low settings or shared seeds for {root}/{name}")
        for n in filters:
            if n not in high["results"] or n not in low["results"]:
                continue
            first, second = (r["results"][n] for r in (high, low))
            difference = first["estimate"] - second["estimate"]
            variances = np.square([first["se_steps"], second["se_steps"]])
            variance = float(variances.sum())
            se = np.sqrt(variance)
            df = variance**2 / np.sum(variances**2 / (np.array(counts) - 1)) if variance else np.inf
            bias = first["bias_bound"] + second["bias_bound"]
            half_width = float(student.ppf(.975, df) * se + bias)
            out.append(dict(high=high["folder"], low=low["folder"], n=n, difference=difference,
                            se_steps=float(se), bias_bound=bias,
                            ci95_plus_bias=[difference - half_width, difference + half_width]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--root", type=Path, action="append")
    selection.add_argument("--run", type=Path, action="append", help="replay one exact completed +2.9000 folder")
    parser.add_argument("--grid-tol", type=float, default=GRID_TOL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    roots = args.root or [Path("outputs/third_ct"), Path("outputs/third_deep")]
    filters = {n: fit_filter(n, args.grid_tol) for n in (32, 48)}
    certificates = {n: certify_filter(weights) for n, weights in filters.items()}
    runs, pending = {}, []
    panels = ["A_high", "A_low"] + [f"{device}_{branch}" for device in "BCDR" for branch in ("high", "low")]
    folders = args.run or [root / panel / "+2.9000" for root in roots for panel in panels]
    for folder in folders:
        if folder.name != "+2.9000" or folder.parent.name not in panels:
            parser.error(f"Unexpected branch or filling in {folder}")
        if not (folder / "steps.csv").is_file():
            if args.run:
                parser.error(f"Missing complete steps.csv in {folder}")
            pending.append(str(folder))
            continue
        runs[folder.parent.parent, folder.parent.name] = finished_run(folder, filters, certificates)
    alternatives = contrasts(runs, filters)
    output_filters = {}
    for n, weights in filters.items():
        beta = next((run["beta"] for run in runs.values()), 1.)
        coefficients = (2 / np.pi) * weights
        output_filters[n] = dict(weights=weights.tolist(), certificate=certificates[n],
                                 pole_beta=beta, pole_controls=pole_controls(weights, beta),
                                 l1_gain=float(abs(coefficients).sum()), l2_gain=float(np.linalg.norm(coefficients)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as destination:
        json.dump(dict(code_sha256=_sha(Path(__file__)), grid_tol=args.grid_tol, filters=output_filters,
                       completed=list(runs.values()), pending=pending, contrasts=alternatives),
                  destination, indent=2, allow_nan=False)
        destination.write("\n")
    print(f"Saved {len(runs)} finished runs and {len(alternatives)} contrasts to {args.out}")


if __name__ == "__main__":
    main()
