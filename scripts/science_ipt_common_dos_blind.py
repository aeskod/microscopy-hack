#!/usr/bin/env python3
"""Bound the common-DOS inverse-potential error for two temperatures."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import sys
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import scipy
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq, linprog
from scipy.special import expit


KB = 0.08617333262
MASS = 8.0
TAIL_MARGIN = 28.0
ROUNDING_RESERVE = 1e-7
FIT_RESERVE = 1e-5
Z_SOURCE = "41467_2026_76179_MOESM4_ESM.xlsx"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def integrate(x, derivative, query):
    """Integrate the piecewise linear derivative exactly from neutrality."""
    if np.any(np.diff(x) <= 0) or not x[0] <= 0 <= query[-1] <= x[-1]:
        raise ValueError("The source must cover neutrality and all query points.")
    knots = np.unique(np.r_[x, query, 0.0])
    potential = cumulative_trapezoid(np.interp(knots, x, derivative), knots, initial=0)
    return np.interp(query, knots, potential) - np.interp(0.0, knots, potential)


def zhang(archive, nu):
    with ZipFile(archive) as outer:
        table = outer.read(Z_SOURCE)
    with ZipFile(io.BytesIO(table)) as inner:
        sheet = ET.fromstring(inner.read("xl/worksheets/sheet1.xml"))
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rows = np.array(
        [[float(value.text) for value in row.iter(f"{ns}v")]
         for row in sheet.find(f"{ns}sheetData")]
    ).reshape(79, 301, 3)
    temperatures = np.array([11.40675, 40.75045])
    curves = []
    for temperature in temperatures:
        selected = rows[np.isclose(rows[:, 0, 1], temperature, rtol=0, atol=1e-7)]
        if len(selected) != 1 or not np.allclose(selected[0, :, 1], temperature, rtol=0, atol=1e-7):
            raise ValueError(f"Expected one row of measurements at {temperature} K.")
        x, _, derivative = selected[0].T
        curves.append(integrate(x, 0.67 * derivative, nu))
    return temperatures, np.array(curves), {str(archive): sha256(archive.read_bytes()),
                                           Z_SOURCE: sha256(table)}


def saito(table, nu):
    with table.open(encoding="utf-8-sig", newline="") as handle:
        labels, *rows = csv.reader(handle)
    temperatures = np.array([12.0, 40.0])
    curves = []
    for temperature in temperatures:
        col = labels.index(f"{temperature:g}K")
        pairs = np.array([(float(row[col + 1]), float(row[col + 2])) for row in rows
                          if len(row) > col + 2 and row[col + 1] and row[col + 2]])
        curves.append(integrate(*pairs.T, nu))
    return temperatures, np.array(curves), {str(table): sha256(table.read_bytes())}


def inverse(energy, mass, temperature, occupancy):
    thermal = KB * temperature
    left, right = min(energy) - 50 * thermal, max(energy) + 50 * thermal
    return brentq(lambda w: expit((w - energy) / thermal) @ mass - occupancy,
                  left, right, xtol=1e-11)


def synthetic(nu, common):
    temperatures = np.array([11.40675, 40.75045])
    energy = np.array([-24.2, -13.6, -1.2, 7.7, 18.2, 32.1])
    mass = np.array([0.7, 1.6, 1.4, 1.9, 1.3, 1.1])
    scale = 1.0 if common else 0.15
    offsets = [6.13, -4.27]
    curves = np.array([
        [inverse(e, mass, t, n + 4.0) - a for n in nu]
        for e, t, a in zip([energy, scale * energy], temperatures, offsets)
    ])
    return temperatures, curves, {
        "energy_meV": energy.tolist(), "mass": mass.tolist(),
        "hot_energy_scale": scale, "input_offsets_meV": offsets,
    }


class Bound:
    def __init__(self, nu, temperatures, curves, step):
        self.n = nu + 4.0
        self.temperatures = temperatures
        self.t = KB * temperatures
        self.v = curves
        self.step = step
        self.count = len(nu)
        self.sign = np.tile([1, -1], len(self.t)).repeat(self.count)
        self.target = np.tile(np.r_[self.n, -self.n], len(self.t))
        self.thermal = np.repeat(self.t, 2 * self.count)

    def shift_bounds(self, eps):
        # K_right >= K_left - 1/4 if their centers differ by this buffer.
        cold, hot = self.v
        buffer = math.log(3.0) * float(sum(self.t)) + ROUNDING_RESERVE
        if self.n[-1] - self.n[0] <= MASS / 4:
            raise ValueError("The endpoint occupancy difference must exceed 2.")
        return (cold[0] - hot[-1] - 2 * eps - buffer,
                cold[-1] - hot[0] + 2 * eps + buffer)

    def system(self, eps, low=0.0, high=0.0, relaxed=False):
        centers = np.stack([self.v - eps, self.v + eps], axis=1)
        if len(self.t) == 2:
            centers[1, 0] += low
            centers[1, 1] += high
        centers = centers.ravel()
        left = float(np.min(centers - TAIL_MARGIN * self.thermal))
        right = float(np.max(centers + TAIL_MARGIN * self.thermal))
        grid = np.linspace(left, right, math.ceil((right - left) / self.step) + 1)
        matrix = self.sign[:, None] * expit((centers[:, None] - grid) / self.thermal[:, None])
        allowance = np.zeros_like(centers)
        if relaxed:
            width = np.max(np.diff(grid))
            # 1/(6 sqrt(3)) < 0.1, giving a conservative interpolation term.
            allowance = MASS * (width**2 / (80 * self.thermal**2) + 1e-12)
        return grid, centers, matrix, self.target + allowance

    def solve(self, matrix, target):
        # The slack makes every LP feasible. The dual is used solely to find weights.
        cols = matrix.shape[1]
        return linprog(
            np.r_[np.zeros(cols), 1.0],
            A_ub=np.column_stack([matrix, -np.ones(len(target))]), b_ub=target,
            A_eq=np.r_[np.ones(cols), 0.0][None, :], b_eq=[MASS],
            bounds=(0.0, None), method="highs-ds",
            options={"primal_feasibility_tolerance": 1e-8,
                     "dual_feasibility_tolerance": 1e-8},
        )

    def witness(self, eps, shift, system, mass):
        grid, _, matrix, target = system
        mass = np.maximum(mass, 0.0)
        if mass.sum() <= 0:
            return None
        mass *= MASS / mass.sum()
        if np.max(matrix @ mass - target) > 1e-8:
            return None
        use = mass > 0
        energy, mass = grid[use], mass[use]
        comparison = self.v.copy()
        if len(self.t) == 2:
            comparison[1] += shift
        exact = np.array([
            [inverse(energy, mass, t, y) for y in self.n]
            for t in self.temperatures
        ])
        error = np.abs(exact - comparison)
        upper = float(np.max(error)) + FIT_RESERVE
        # Evaluate the witness atoms directly since the new system has its own grid.
        _, centers, _, certified_target = self.system(upper, shift, shift)
        slack = certified_target - (self.sign[:, None] *
            expit((centers[:, None] - energy) / self.thermal[:, None])) @ mass
        if np.min(slack) <= 0 or upper > eps + 2 * FIT_RESERVE:
            return None
        return {
            "upper_meV": upper, "shift_hot_meV": shift, "energy_meV": energy.tolist(),
            "atom_mass": mass.tolist(), "max_error_per_temperature_meV": error.max(axis=1).tolist(),
            "min_occupancy_bracket_margin": float(np.min(slack)),
        }

    def try_shift(self, eps, shift):
        system = self.system(eps, shift, shift)
        result = self.solve(system[2], system[3])
        if not result.success or result.fun > 1e-8:
            return None
        return self.witness(eps, shift, system, result.x[:-1])

    def explore(self, eps, preferred, box_limit, box_width):
        for shift in dict.fromkeys((preferred, 0.0)):
            fit = self.try_shift(eps, shift)
            if fit:
                return "upper", fit
        root = self.shift_bounds(eps)
        queue = [root]
        proofs, unresolved = [], []
        for _ in range(box_limit):
            if not queue:
                break
            low, high = queue.pop()
            mid = (low + high) / 2
            _, _, matrix, target = self.system(eps, low, high, relaxed=True)
            result = self.solve(matrix, target)
            if result.success and result.fun > ROUNDING_RESERVE:
                y = np.maximum(-result.ineqlin.marginals, 0.0)
                if y.sum() > 0:
                    y /= y.sum()
                    gap = MASS * np.min(y @ matrix) - y @ target
                    if gap > ROUNDING_RESERVE:
                        proofs.append({"box_meV": [low, high], "gap_float": float(gap),
                                       "rows": np.flatnonzero(y).tolist(), "y": y[y > 0].tolist()})
                        continue
            if high - low <= 1.0:
                fit = self.try_shift(eps, mid)
                if fit:
                    return "upper", fit
            if high - low <= box_width:
                unresolved.append((low, high))
            else:
                children = [(low, mid), (mid, high)]
                children.sort(key=lambda box: abs(sum(box) / 2 - preferred), reverse=True)
                queue.extend(children)
        if queue or unresolved:
            return "unresolved", {"pending_boxes": len(queue) + len(unresolved),
                                  "proved_boxes": len(proofs)}
        proofs.sort(key=lambda proof: proof["box_meV"])
        return "lower", {"lower_meV": eps, "all_shifts_meV": root, "parts": proofs}

    def verify_lower(self, proof):
        """Recheck the returned separating inequalities independent of HiGHS."""
        parts = proof["parts"]
        edges = [part["box_meV"] for part in parts]
        if edges[0][0] != proof["all_shifts_meV"][0] or edges[-1][1] != proof["all_shifts_meV"][1]:
            raise ArithmeticError("The certificates miss an endpoint.")
        if any(a[1] != b[0] for a, b in zip(edges, edges[1:])):
            raise ArithmeticError("The certificates leave a gap.")
        smallest = float("inf")
        with localcontext() as context:
            context.prec = 40
            for part in parts:
                grid, centers, _, _ = self.system(proof["lower_meV"], *part["box_meV"], relaxed=True)
                weights = [Decimal.from_float(f) for f in part["y"]]
                signs = [int(self.sign[i]) for i in part["rows"]]
                loc = [Decimal.from_float(float(centers[i])) for i in part["rows"]]
                t = [Decimal.from_float(float(self.thermal[i])) for i in part["rows"]]
                energy = [Decimal.from_float(float(e)) for e in grid]
                width = max(b - a for a, b in zip(energy, energy[1:]))
                rhs = sum(w * (Decimal.from_float(float(self.target[i])) +
                          8 * (width**2 / (80 * ti**2) + Decimal("1e-12")))
                          for w, ti, i in zip(weights, t, part["rows"]))
                min_lhs = min(sum(s * w / (1 + ((e - a) / ti).exp())
                                  for s, w, a, ti in zip(signs, weights, loc, t))
                              for e in energy)
                gap = float(8 * min_lhs - rhs)
                if gap <= ROUNDING_RESERVE:
                    raise ArithmeticError("The separating inequality fails at higher precision.")
                part["gap_decimal"] = gap
                smallest = min(smallest, gap)
        proof["min_gap_decimal"] = smallest

    def search(self, resolution, box_limit, box_width):
        lower, upper = None, None
        history = []
        preferred = 0.0
        trials = [0.0, 0.01, 0.06, 0.15, 0.35, 0.75, 1.5, 3.0, 6.0, 12.0, 24.0, 48.0]
        for eps in trials:
            status, result = self.explore(eps, preferred, box_limit, box_width)
            history.append([eps, status])
            if status == "lower":
                lower = result
            elif status == "upper":
                upper = result
                preferred = upper["shift_hot_meV"]
                break
        if upper:
            a, b = (lower["lower_meV"] if lower else 0.0), upper["upper_meV"]
            for _ in range(12):
                if b - a <= resolution:
                    break
                eps = (a + b) / 2
                status, result = self.explore(eps, preferred, box_limit, box_width)
                history.append([eps, status])
                if status == "lower":
                    lower = result
                    a = eps
                elif status == "upper":
                    upper = result
                    preferred = upper["shift_hot_meV"]
                    b = upper["upper_meV"]
                else:
                    # Close to the grid/box resolution, use the proved side of the bracket.
                    break
        if lower:
            self.verify_lower(lower)
        return {"lower_certificate": lower, "upper_witness": upper, "trials": history}


def single_temperature_fit(nu, temperatures, curves, eps, energy_step):
    return [
        Bound(nu, np.array([t]), np.array([v]), energy_step).try_shift(eps, 0.0)
        for t, v in zip(temperatures, curves)
    ]


class DirectedCheck:
    """Check a stored certificate for the supplied, already-integrated curves."""

    def __init__(self, bound, nu):
        self.down = Context(prec=40, rounding=ROUND_FLOOR)
        self.up = Context(prec=40, rounding=ROUND_CEILING)
        self.t = [Decimal(str(float(t))) * Decimal(str(KB)) for t in bound.temperatures]
        self.nu = [Decimal.from_float(float(n)) for n in nu]
        self.v = [[Decimal.from_float(float(w)) for w in v] for v in bound.v]
        self.bound = bound

    def total(self, values, rounding):
        result = Decimal(0)
        for value in values:
            result = rounding.add(result, value)
        return result

    def center(self, row, eps, low, high):
        group, j = divmod(row, len(self.nu))
        temperature, side = divmod(group, 2)
        sign = 1 if side == 0 else -1
        offset = (low, high)[side] if temperature else Decimal(0)
        error = eps.copy_negate() if side == 0 else eps
        w = self.v[temperature][j]
        return (self.down.add(self.down.add(w, offset), error),
                self.up.add(self.up.add(w, offset), error), self.t[temperature], sign, self.nu[j])

    def signed_kernel_lower(self, energy, center):
        low, high, thermal, sign, _ = center
        if sign == 1:
            ratio = self.up.divide(self.up.subtract(energy, low), thermal)
            # Decimal.exp rounds to nearest, including when the context is directed.
            den = self.up.add(1, self.up.next_plus(self.up.exp(ratio)))
            return self.down.divide(1, den)
        ratio = self.down.divide(self.down.subtract(energy, high), thermal)
        den = self.down.add(1, self.down.next_minus(self.down.exp(ratio)))
        return self.up.divide(1, den).copy_negate()

    def target_upper(self, sign, nu):
        return self.up.add(nu, 4) if sign == 1 else self.up.subtract(nu.copy_negate(), 4)

    def lower_certificate(self, proof):
        eps = Decimal.from_float(proof["lower_meV"])
        buffer = self.up.multiply(self.up.add(*self.t), self.up.next_plus(self.up.ln(3)))
        pad = self.up.add(self.up.multiply(2, eps), buffer)
        cold, hot = self.v
        necessary_left = self.down.subtract(self.down.subtract(cold[0], hot[-1]), pad)
        necessary_right = self.up.add(self.up.subtract(cold[-1], hot[0]), pad)
        endpoint_gap = self.down.subtract(self.nu[-1], self.nu[0])
        actual_left, actual_right = map(Decimal.from_float, proof["all_shifts_meV"])
        if endpoint_gap <= 2 or actual_left > necessary_left or actual_right < necessary_right:
            raise ArithmeticError("The certified range must cover all possible shifts.")
        supported_tail = Decimal("27.9")
        tail_error = Decimal("1e-12")
        if self.up.next_plus(self.up.exp(supported_tail.copy_negate())) >= tail_error:
            raise ArithmeticError("The tail allowance is too small.")
        edge = actual_left
        smallest = Decimal("Infinity")
        for part in proof["parts"]:
            low, high = map(Decimal.from_float, part["box_meV"])
            if edge != low or high <= low:
                raise ArithmeticError("A shift interval is missing or malformed.")
            edge = high
            grid = self.bound.system(float(eps), float(low), float(high), relaxed=True)[0]
            energy = list(map(Decimal.from_float, map(float, grid)))
            width = max(self.up.subtract(b, a) for a, b in zip(energy, energy[1:]))
            weights = list(map(Decimal.from_float, part["y"]))
            if not weights or min(weights) <= 0 or len(weights) != len(part["rows"]):
                raise ArithmeticError("The separating weights must be positive.")
            centers = [self.center(row, eps, low, high) for row in part["rows"]]
            target_terms = []
            for y, (wlo, whi, t, sign, n) in zip(weights, centers):
                tail = self.up.multiply(supported_tail, t)
                if min(self.down.subtract(wlo, energy[0]), self.down.subtract(energy[-1], whi)) < tail:
                    raise ArithmeticError("The energy grid does not cover the required tails.")
                den = self.down.multiply(80, self.down.multiply(t, t))
                interpolation = self.up.divide(self.up.multiply(width, width), den)
                slack = self.up.multiply(8, self.up.add(interpolation, tail_error))
                target_terms.append(self.up.multiply(y, self.up.add(self.target_upper(sign, n), slack)))
            rhs = self.total(target_terms, self.up)
            lhs = min(self.total((self.down.multiply(y, self.signed_kernel_lower(e, c))
                                  for y, c in zip(weights, centers)), self.down) for e in energy)
            gap = self.down.subtract(self.down.multiply(8, lhs), rhs)
            if gap <= 0:
                raise ArithmeticError("The directed lower bound on the separation is not positive.")
            smallest = min(gap, smallest)
        if edge != actual_right:
            raise ArithmeticError("The shift coverage misses the right endpoint.")
        return str(smallest)

    def upper_witness(self, witness):
        eps = Decimal.from_float(witness["upper_meV"])
        shift = Decimal.from_float(witness["shift_hot_meV"])
        energy = list(map(Decimal.from_float, witness["energy_meV"]))
        weights = list(map(Decimal.from_float, witness["atom_mass"]))
        if not weights or min(weights) <= 0 or len(weights) != len(energy):
            raise ArithmeticError("The witness atoms must be paired with positive masses.")
        mass_lo = self.total(weights, self.down)
        mass_hi = self.total(weights, self.up)
        smallest = Decimal("Infinity")
        for row in range(len(self.bound.target)):
            c = self.center(row, eps, shift, shift)
            _, _, _, sign, n = c
            # Bound A x from above via a lower bound on -A x.
            neg = (c[0], c[1], c[2], -sign, c[4])
            rounding, den = (self.down, mass_hi) if sign == -1 else (self.up, mass_lo)
            mass = [rounding.divide(rounding.multiply(8, w), den) for w in weights]
            lhs_neg = self.total((self.down.multiply(w, self.signed_kernel_lower(e, neg))
                                  for w, e in zip(mass, energy)), self.down)
            target = self.target_upper(-sign, n).copy_negate()
            smallest = min(smallest, self.down.add(target, lhs_neg))
        if smallest <= 0:
            raise ArithmeticError("The directed lower bound on the witness margin is not positive.")
        return str(smallest)


def audit(paths):
    checks = []
    for path in paths:
        result = json.loads(path.read_text())
        args = result["command"]
        step = float(args[args.index("--energy-step") + 1]) if "--energy-step" in args else 0.25
        nu, temperatures, curves = map(np.array, (result["nu"], result["temperatures_K"], result["v_meV"]))
        check = DirectedCheck(Bound(nu, temperatures, curves, step), nu)
        lower, upper = result["lower_certificate"], result["upper_witness"]
        entry = {"file": str(path), "sha256": sha256(path.read_bytes())}
        if lower:
            entry["min_directed_lower_gap"] = check.lower_certificate(lower)
            toler = 0.75 * lower["lower_meV"]
            fits = single_temperature_fit(nu, temperatures, curves, toler, step)
            entry["separate_dos_attempt_meV"] = toler
            entry["separate_dos"] = []
            for t, v, fit in zip(temperatures, curves, fits):
                separate = DirectedCheck(Bound(nu, np.array([t]), np.array([v]), step), nu)
                if fit:
                    fit["min_directed_upper_margin"] = separate.upper_witness(fit)
                entry["separate_dos"].append(fit)
        if upper:
            entry["min_directed_upper_margin"] = check.upper_witness(upper)
        checks.append(entry)
        summary = {k: v for k, v in entry.items() if k != "separate_dos"}
        if "separate_dos" in entry:
            summary["separate_upper_meV"] = [fit["upper_meV"] if fit else None
                                             for fit in entry["separate_dos"]]
        print(json.dumps(summary), flush=True)
    return {"checks": checks, "command": sys.argv,
            "script_sha256": sha256(Path(__file__).read_bytes()), "seed": None,
            "revision": os.environ.get("STUDY_REVISION"), "platform": platform.platform(),
            "cpu_affinity": sorted(os.sched_getaffinity(0))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=["zhang", "saito", "synthetic-shared", "synthetic-distinct"])
    parser.add_argument("--L", type=float, default=20.207)
    parser.add_argument("--nu-step", type=float, default=0.1)
    parser.add_argument("--energy-step", type=float, default=0.25)
    parser.add_argument("--resolution", type=float, default=0.06)
    parser.add_argument("--box-limit", type=int, default=100)
    parser.add_argument("--box-width", type=float, default=0.035)
    parser.add_argument("--zhang", type=Path, default=Path("outputs/primary/zhang/supplementaryFiles_"))
    parser.add_argument("--saito", type=Path, default=Path("outputs/primary/saito/Fig4.csv"))
    parser.add_argument("--verify-existing", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.verify_existing:
        result = audit(args.verify_existing)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write("\n")
        return
    if not args.case or min(args.nu_step, args.energy_step, args.box_width, args.resolution) <= 0:
        parser.error("Provide a case and positive grid and search resolutions.")
    intervals = round(3.8 / args.nu_step)
    if not math.isclose(intervals * args.nu_step, 3.8):
        parser.error("The positive nu step must divide 3.8.")
    nu = np.linspace(0.0, 3.8, intervals + 1)
    if args.case == "zhang":
        temperatures, u, source = zhang(args.zhang, nu)
    elif args.case == "saito":
        temperatures, u, source = saito(args.saito, nu)
    else:
        temperatures, u, source = synthetic(nu, args.case == "synthetic-shared")
    v = u if args.case.startswith("synthetic") else u + args.L * nu
    bound = Bound(nu, temperatures, v, args.energy_step)
    report = bound.search(args.resolution, args.box_limit, args.box_width)
    lower, upper = report["lower_certificate"], report["upper_witness"]
    if lower:
        eps = lower["lower_meV"]
        report["separate_temperature_witnesses_at_lower"] = single_temperature_fit(
            nu, temperatures, v, eps, args.energy_step
        )
    if args.case == "synthetic-shared" and (lower or not upper or upper["upper_meV"] > 0.02):
        raise ArithmeticError("Shared synthetic DOS control failed.")
    if args.case == "synthetic-distinct" and (not lower or lower["lower_meV"] <= 0.01):
        raise ArithmeticError("Distinct synthetic DOS control failed.")
    report.update(
        case=args.case, L_meV=None if args.case.startswith("synthetic") else args.L,
        temperatures_K=temperatures.tolist(), nu=nu.tolist(), u_meV=u.tolist(), v_meV=v.tolist(),
        source=source, command=sys.argv, revision=os.environ.get("STUDY_REVISION"),
        script_sha256=sha256(Path(__file__).read_bytes()), seed=None, platform=platform.platform(),
        cpu=next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")), None), python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, thread_env={
            name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
        },
    )
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({
        "case": args.case, "L": report["L_meV"], "nu_step": args.nu_step,
        "lower": lower["lower_meV"] if lower else 0.0,
        "upper": upper["upper_meV"] if upper else None,
        "separate": [fit["upper_meV"] if fit else None
                     for fit in report.get("separate_temperature_witnesses_at_lower", [])],
        "trials": report["trials"],
    }), flush=True)


if __name__ == "__main__":
    main()
