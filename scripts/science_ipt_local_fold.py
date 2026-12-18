"""Resolve the local-atom IPT path failure and test smaller closed paths."""
import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.integrate import simpson

from cascade_science.radial import Hexagon
from cascade_science.spline_integral import SplineGrid
from cascade_science.thf_reference import Lattice, Problem
from science_ipt_anchor import PinnedAtom
from science_ipt_axis import configuration
from science_ipt_cycle import BETA, shell
from science_ipt_folds import correct, pack, unpack
from science_ipt_maxwell import conjugate
from science_ipt_nested import evaluate
from science_ipt_recover import fixed
from science_ipt_runs import CONTROL, digest, prepare
from science_ipt_weights import write_csv

# lattice length (0 for radial integration), positive frequencies, arc step, stable spline
LEVELS = {
    "base": (6, 512, 2., True),
    "half": (6, 512, 1., True),
    "original": (6, 512, 2., False),
    "frequency": (6, 1024, 2., True),
    "mesh": (12, 1024, 2., True),
    "radial": (0, 1024, 2., True),
}
TARGETS = (.6, .65, .675, .6875, .69, .7, .7025, .71, .715, .72, .725, .74)
RADII = (.01, .005, .0025)


def residual(row):
    return max(row["ds"], 40*row["dvf"])


def initial(q, nu):
    state, row, _ = q.solve(nu, None, mix=.2, maxit=450, tol=5.e-9)
    if not row["converged"]:
        raise RuntimeError(f"No initial root at {nu}")
    return state, row


def restore(x, row):
    return unpack(x, SimpleNamespace(mu_c=row["mu_c"], mt=row["mt"]))[1]


def trace(q, sign, step):
    """Start afresh on either side. The stop criterion does not count turns."""
    start, stop = (.5, .75) if sign == 1 else (.75, .5)
    state, row = initial(q, start)
    x = pack(start, state)
    tangent = np.zeros_like(x)
    tangent[0] = sign
    points, rows = [x], [dict(calls=0, **row)]
    for j in range(1, 301):
        ds = .08 if j == 1 else step
        for scale in (1., .5, .25, .125, .0625):
            try:
                y, _, row = correct(q, x+scale*ds*tangent, tangent, state)
            except (ArithmeticError, ValueError, RuntimeError):
                continue
            length = np.linalg.norm(y-x)
            # The first plane fixes nu and need not be normal to the branch.
            if .99*scale*ds <= length and (j == 1 or length < 1.6*scale*ds):
                break
        else:
            raise RuntimeError(f"Continuation failed near nu={x[0]/80}")
        if (row["charge_error"] > 1e-8 or row["n0_error"] > 1e-8
                or not np.isfinite(list(row.values())).all()):
            raise ArithmeticError("Invalid arc point")
        tangent = (y-x)/length
        x, state = y, restore(y, row)
        points.append(y)
        rows.append(dict(**row, iterations=None, converged=None))
        if (row["nu"]-stop)*sign >= 0:
            return np.array(points), rows
    raise RuntimeError("Arc budget exhausted")


def turns(q, points, rows):
    """Locate extrema by correcting on planes transverse to a frozen secant."""
    for j in range(1, len(points)-1):
        left, center, right = points[j-1:j+2]
        if (left[0]-center[0])*(right[0]-center[0]) <= 0:
            continue
        tangent = (right-left)/np.linalg.norm(right-left)
        row = rows[j]
        for h in (1., .25, .0625):
            near = restore(center, row)
            sides = [correct(q, center+s*h*tangent, tangent, near)[2] for s in (-1, 1)]
            a, b = sides
            before = row["nu"]
            second = a["nu"]-2*before+b["nu"]
            offset = h*(a["nu"]-b["nu"])/(2*second)
            if abs(offset) > 2*h:
                raise ArithmeticError("Turning point moved outside the local neighborhood")
            rate = (b["mu_f"]-a["mu_f"])/(2*h)
            curvature = second/(h*rate)**2
            center, _, row = correct(q, center+offset*tangent, tangent, near)
            yield dict(j=j, h=h, offset=offset, curvature=curvature, rate=rate, nu_minus=a["nu"],
                       nu_before=before, nu_plus=b["nu"], **row), restore(center, row)


def pinned(q, turn, state):
    """Differentiate R(a,nu)=mu_f(a,nu)-a on the pinned-atom problem."""
    pin = PinnedAtom(q.model, q.lattice, BETA, q.grid.size, 0.)
    pin.grid = q.grid
    anchor, nu = turn["mu_f"], turn["nu"]
    tests = []

    def solve(da, dn, seed):
        pin.anchor = anchor+da
        result, row = fixed(pin, nu+dn, seed)
        tests.append(row)
        return result, row["mu_f"]-pin.anchor

    # Return from a perturbed problem so this is a fresh solve, even at the center.
    away, _ = solve(0., .0001, state)
    _, r = solve(0., 0., away)
    for h in (.004, .002):
        delta = h/40
        a, b = (solve(s*h, 0., state)[1] for s in (-1, 1))
        c, d = (solve(0., s*delta, state)[1] for s in (-1, 1))
        ra, raa, rn = (b-a)/(2*h), (a-2*r+b)/h**2, (d-c)/(2*delta)
        yield dict(nu=nu, anchor=anchor, da=h, dnu=delta, R=r, R_a=ra, R_aa=raa,
                   R_nu=rn, curvature=-raa/rn, arc_curvature=turn["curvature"],
                   max_residual=max(map(residual, tests)), max_charge=max(v["charge_error"] for v in tests))


def intersection(q, nu, x, a, y, b):
    """Invert a quadratic turn with a square root. Bisect the arc if Newton strays."""
    for depth in range(9):
        f = (nu-a["nu"])/(b["nu"]-a["nu"])
        if "curvature" in a:
            f = np.sqrt(f)
        if "curvature" in b:
            f = 1-np.sqrt(1-f)
        predictor = (1-f)*x+f*y
        predictor[0] = 80*nu
        start = restore(predictor, a if f < .5 else b)
        length = np.linalg.norm(y-x)
        direction = (y-x)/length
        try:
            state, _ = fixed(q, nu, start)
            solution = pack(nu, state)
            distance = np.linalg.norm(solution-predictor)
            projection = np.dot(solution-x, direction)/length
            if distance < .5*length and -1e-5 <= projection <= 1+1e-5:
                return state, dict(correction=distance, projection=projection, subdivisions=depth)
        except (ArithmeticError, ValueError, RuntimeError):
            pass
        middle, _, row = correct(q, (x+y)/2, direction, start)
        if min(a["nu"], row["nu"]) <= nu < max(a["nu"], row["nu"]):
            y, b = middle, row
        else:
            x, a = middle, row
    raise RuntimeError(f"No fixed-filling correction at {nu}")


def crossings(q, points, rows, extrema):
    """Refined extrema can expose branches missed by both coarse neighbors."""
    rows, points = rows.copy(), points.copy()
    for j, (turn, vertex) in extrema.items():
        rows[j], points[j] = turn, vertex
    for nu in TARGETS:
        roots = []
        for j, (a, b) in enumerate(zip(rows, rows[1:])):
            if not min(a["nu"], b["nu"]) <= nu < max(a["nu"], b["nu"]):
                continue
            state, info = intersection(q, nu, points[j], a, points[j+1], b)
            row, proof, _ = evaluate(q, nu, state)
            roots.append((dict(j=j, **info, **row), proof, state))
        yield from sorted(roots, key=lambda r: r[0]["mu"])


def sweep(q, out, step):
    witnesses, roots, states, folds, vertices, derivatives = [], [], [], [], [], []
    for sign in (1, -1):
        points, rows = trace(q, sign, step)
        extrema = {}
        write_csv(out/f"arc_{sign}.csv", rows)
        np.savez_compressed(out/f"arc_{sign}.npz", x=points)
        for turn, state in turns(q, points, rows):
            folds.append(dict(sign=sign, **turn))
            vertices.append(pack(turn["nu"], state))
            if turn["h"] == .0625:
                extrema[turn["j"]] = turn, vertices[-1]
                derivatives.extend(dict(sign=sign, **r) for r in pinned(q, turn, state))
                print(sign, "turn", turn["nu"], turn["mu"], turn["margin"], flush=True)
        for row, proof, state in crossings(q, points, rows, extrema):
            witnesses.append(dict(model=CONTROL, sign=sign, nu=row["nu"], mu=row["mu"], **proof))
            roots.append(dict(sign=sign, **row, reason=proof["reason"], upper_e14=proof["upper_e14"]))
            states.append(pack(row["nu"], state))
        print(sign, len(points), "arc points", max(map(residual, rows)), flush=True)
    if folds:
        write_csv(out/"folds.csv", folds)
        np.savez_compressed(out/"folds.npz", x=vertices)
        write_csv(out/"pinned.csv", derivatives)
    write_csv(out/"roots.csv", roots)
    write_csv(out/"witnesses.csv", witnesses)
    np.savez_compressed(out/"roots.npz", x=states)
    errors = []
    for nu in TARGETS:
        a, b = [[j for j, r in enumerate(roots) if r["nu"] == nu and r["sign"] == sign]
                for sign in (1, -1)]
        matched = list(zip(a, b)) if len(a) == len(b) else []
        errors.append(dict(nu=nu, up=len(a), down=len(b), max_delta_mu=max(
            (abs(roots[i]["mu"]-roots[j]["mu"]) for i, j in matched), default=None),
            max_delta_x=max((abs(states[i]-states[j]).max() for i, j in matched), default=None)))
    write_csv(out/"agreement.csv", errors)
    cold = []
    for nu in (.6875, .7):
        state, row, _ = q.solve(nu, None, mix=.2, maxit=450, tol=5.e-9)
        distances = [abs(pack(nu, state)-v).max() for r, v in zip(roots, states, strict=True)
                     if r["nu"] == nu and r["sign"] == 1]
        cold.append(dict(**row, min_delta_x=min(distances, default=None)))
    write_csv(out/"cold.csv", cold)


def circulation(rows, stride):
    """Signed integral with separate Simpson weights on each straight side."""
    if stride <= 0 or len(rows) < 9 or (len(rows)-1) % (8*stride):
        raise ValueError("Need an even number of panels per side after subsampling")
    data = rows[::stride]
    n = (len(data)-1)//4
    parts = dict(nu=0., u=0.)
    for side in range(4):
        block = data[n*side:n*(side+1)+1]
        # Starting at the same corner, a clockwise traversal is vertical first.
        horizontal = all(r["u"] == block[0]["u"] for r in block)
        vertical = all(r["nu"] == block[0]["nu"] for r in block)
        if horizontal == vertical:
            raise ValueError("A side must vary along exactly one coordinate")
        axis, field = ("nu", "mu") if horizontal else ("u", "X")
        parts[axis] += simpson([r[field] for r in block], x=[r[axis] for r in block])
    return parts["nu"], parts["u"]


def loops(model, q, out, n):
    """Re-solve the closing point and compare both directions at all nodes."""
    def at(du):
        obj = Problem(replace(model, u=model.u+du), q.lattice, BETA, q.grid.size, 0., "local")
        obj.grid = q.grid
        return obj

    center, _ = initial(at(0.), .6)
    nodes, totals = [], []
    for radius in RADII:
        path = [(.6+10*radius*(nu-.6), 5*radius*du) for nu, du in shell(n)]
        forward = {}
        for sign in (1, -1):
            state = center
            rows, difference = [], 0.
            for j in range(4*n+1):
                i = j*sign % (4*n)
                nu, du = path[i]
                state, row = fixed(at(du), nu, state)
                vector = pack(nu, state)
                if not j:
                    first = vector
                if sign > 0 and j < 4*n:
                    forward[i] = vector
                difference = max(difference, abs(vector-forward[i]).max())
                rows.append(dict(radius=radius, sign=sign, j=j, u=model.u+du,
                                 X=conjugate(row["nf"], row["pair"]), **row))
            nodes.extend(rows)
            for stride in (1, 2, 4, 8):
                if n % (2*stride):
                    continue
                a, b = circulation(rows, stride)
                totals.append(dict(radius=radius, sign=sign, intervals=n//stride, horizontal=a,
                                   vertical=b, cycle=a+b, normalized=sign*(a+b)/(80*radius**2),
                                   closure=abs(vector-first).max(), difference=difference,
                                   min_margin=min(r["margin"] for r in rows),
                                   max_residual=max(map(residual, rows)),
                                   max_charge=max(r["charge_error"] for r in rows)))
                if stride == 1:
                    print("small loop", radius, sign, totals[-1]["normalized"], difference, flush=True)
    write_csv(out/"nodes.csv", nodes)
    write_csv(out/"loops.csv", totals)


def linearization(q, row, state, h, fold):
    """Check the right/left null directions and the rank-one feedback independently."""
    nu = row["nu"]
    y = pack(nu, state)[1:]
    # Avoid an early return of crossing() for tiny changes in a high-frequency component.
    near = SimpleNamespace(mu_c=row["mu_c"]+.25, mt=row["mt"]+.25)

    def residual_at(z, filling=nu, problem=q):
        _, trial = unpack(np.r_[80*filling, z], near)
        raw, data = problem.step(filling, trial)
        return np.r_[pack(filling, raw)[1:]-z, data["mu_f"]]

    base = residual_at(y)
    if abs(base[:-1]).max() > 3e-7 or abs(base[-1]-row["mu_f"]) > 1e-8:
        raise ArithmeticError("Saved root did not replay")
    n = len(y)
    jac = np.empty((n+1, n))
    for j in range(n):
        delta = np.zeros(n)
        delta[j] = h
        jac[:, j] = (residual_at(y+delta)-residual_at(y-delta))/(2*h)
    dn = h/80
    dnu = (residual_at(y, nu+dn)-residual_at(y, nu-dn))/(2*dn)
    u, s, vt = np.linalg.svd(jac[:-1])
    left, right = u[:, -1], vt[-1]
    transverse = left @ dnu[:-1]
    rate = jac[-1] @ right
    curvature = None
    if fold:
        ds = h*16
        d2 = (residual_at(y+ds*right)-2*base+residual_at(y-ds*right))/ds**2
        curvature = -(left @ d2[:-1])/(transverse*rate**2)

    pin = PinnedAtom(q.model, q.lattice, BETA, q.grid.size, 0.)
    pin.grid = q.grid

    def pinned_at(da):
        pin.anchor = base[-1]+da
        return residual_at(y, problem=pin)[:-1]

    da = (pinned_at(h)-pinned_at(-h))/(2*h)
    # J = F_y + F_a (d mu_f/dy), where F is the pinned residual.
    fy = jac[:-1]-np.outer(da, jac[-1])
    sp = np.linalg.svd(fy, compute_uv=False)
    changes = np.linalg.solve(fy, np.column_stack((da, dnu[:-1]-da*dnu[-1])))
    ra, rn = np.array([-1., dnu[-1]])-jac[-1] @ changes
    pin.anchor = base[-1]
    fd = (residual_at(y+h*right, problem=pin)-residual_at(y-h*right, problem=pin))/(2*h)
    check = np.linalg.norm(fy @ right-fd[:-1])/np.linalg.norm(fd[:-1])
    return dict(nu=nu, mu=row["mu"], h=h, fold=fold, sigma_max=s[0], sigma_next=s[-2],
                sigma_min=s[-1], transverse=abs(transverse), rate=abs(rate), curvature=curvature,
                pinned_min=sp[-1], R_a=ra, R_nu=rn, check=check), (s, sp, left, right)


def jacobians(q, source, out):
    """Numerical SVD at the two extrema, with the nearby high-mu root as a control."""
    results, spectra = [], []
    for name in ("folds", "roots"):
        with (source/(name+".csv")).open() as f:
            rows = list(csv.DictReader(f))
        with np.load(source/(name+".npz"), allow_pickle=False) as z:
            for r, x in zip(rows, z["x"], strict=True):
                if int(r["sign"]) != 1:
                    continue
                fold = name == "folds"
                if fold and float(r["h"]) != .0625:
                    continue
                if not fold and not (float(r["nu"]) == .6875 and float(r["mu"]) > 39.):
                    continue
                row = {k: float(r[k]) for k in ("nu", "mu", "mu_f", "mu_c", "mt")}
                for h in ((.002, .001) if fold else (.001,)):
                    result, data = linearization(q, row, restore(x, row), h, fold)
                    print("SVD", result, flush=True)
                    results.append(result)
                    spectra.append(data)
    if len(results) != 5:
        raise ValueError("Expected two refined turns and one nearby high-mu solution")
    write_csv(out/"svd.csv", results)
    np.savez_compressed(out/"spectra.npz", sigma=[s[0] for s in spectra], pinned=[s[1] for s in spectra],
                        left=[s[2] for s in spectra], right=[s[3] for s in spectra])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jacobian-source", type=Path,
                        help="Inspect the base states from an existing study instead of tracing new curves")
    parser.add_argument("--levels", nargs="+", choices=list(LEVELS), default=list(LEVELS))
    parser.add_argument("--intervals", type=int, choices=(0, 4, 8, 16), default=8,
                        help="Panels on each side of the small base and radial contours, 0 to skip")
    args = parser.parse_args()
    if len(set(args.levels)) != len(args.levels):
        parser.error("Duplicate grid level")
    model, lat, hashes = configuration(CONTROL, 6, Path("outputs/qmc"))
    if args.jacobian_source:
        parent = args.jacobian_source
        config = json.loads((parent/"run.json").read_text())["settings"]
        if (config["parameters"] != asdict(model) or config["hashes"] != hashes
                or config["levels"]["base"] != list(LEVELS["base"]) or config["convention"] != "local"
                or config["beta"] != BETA or config["u_shift"] != -4. or config["gamma"] != 0.):
            raise ValueError("The parent run uses different inputs")
        source = parent/"base"
        files = {p.name: digest(p) for p in (parent/"run.json", source/"folds.csv", source/"folds.npz",
                                             source/"roots.csv", source/"roots.npz")}
        prepare(args.out, source=files, inputs=config, differences=[.002, .001], seed=None)
        q = Problem(replace(model, u=model.u-4.), lat, BETA, 512, 0., "local")
        q.grid = SplineGrid(BETA, 512)
        jacobians(q, source, args.out)
        return
    levels = {key: LEVELS[key] for key in args.levels}
    prepare(args.out, model=CONTROL, parameters=asdict(model), hashes=hashes, beta=BETA, gamma=0.,
            levels=levels, radial_order=192, convention="local", u_shift=-4., targets=TARGETS,
            radii=RADII, intervals=args.intervals, seed=None)
    for key, (length, size, step, stable) in levels.items():
        print(key, length, size, step, stable, flush=True)
        out = args.out/key
        out.mkdir()
        lattice = Hexagon(model, 192) if not length else (lat if length == 6 else Lattice.build(model, length))
        q = Problem(replace(model, u=model.u-4.), lattice, BETA, size, 0., "local")
        if stable:
            q.grid = SplineGrid(BETA, size)
        sweep(q, out, step)
        if args.intervals and key in ("base", "radial"):
            loops(model, q, out, args.intervals)


if __name__ == "__main__":
    main()
