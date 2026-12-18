"""Does a failed change of k quadrature meet a turning point at fixed total filling?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cascade_science.radial import Hexagon
from cascade_science.spline_integral import SplineGrid
from cascade_science.thf_reference import Lattice, Problem, State
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_folds import correct, pack, unpack
from science_ipt_nested import BETA
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv


class Mixture:
    """Keep the same two complex arguments in the two k measures."""
    def __init__(self, left, right):
        self.left, self.right = left, right
        self.alpha = 0.

    @property
    def variance(self):
        return (1-self.alpha)*self.left.variance+self.alpha*self.right.variance

    def green(self, f, c):
        a, b = self.left.green(f, c)
        x, y = self.right.green(f, c)
        return (1-self.alpha)*a+self.alpha*x, (1-self.alpha)*b+self.alpha*y


class GridControl:
    """Vary the quadrature weight alpha, using a fixed filling in Problem.step."""
    def __init__(self, p, nu, size, length, order):
        right = Lattice.build(p, length) if length else Hexagon(p, order)
        self.lat = Mixture(Lattice.build(p, 6), right)
        self.q = Problem(p, self.lat, BETA, size)
        self.q.grid = SplineGrid(BETA, size)
        self.nu = nu

    def step(self, alpha, st):
        # Tiny evaluations just outside the segment are allowed for the derivative.
        # The stored roots themselves must have alpha in [0,1].
        if not -.03 < alpha < 1.03:
            raise ValueError("Step far outside convex segment")
        self.lat.alpha = alpha
        state, r = self.q.step(self.nu, st)
        return state, dict(r, alpha=alpha)


def trial(q, x, normal, st):
    y, _, r = correct(q, x, normal, st)
    a, new = unpack(y, st)
    if (not 0 <= a <= 1 or abs(r["alpha"]-a) > 1.e-12 or r["charge_error"] > 1.e-8
            or r["n0_error"] > 1.e-8 or abs(r["nu"]-q.nu) > 1.e-12
            or not np.isfinite(list(r.values())).all()):
        raise ArithmeticError("Arc point failed its postcondition")
    return y, State(new.vf, r["mu_c"], r["mt"], new.sigma), r


def walk(q, st, ds):
    x = pack(0., st)
    direction = np.zeros_like(x)
    direction[0] = 1.
    # Fix alpha=0 on the new grid. The filling remains a constant of GridControl.
    x, st, r = trial(q, x, direction, st)
    rows, points = [r], [x]
    for j in range(1, 260):
        for fraction in (1., .5, .25, .125, .0625, .03125):
            step = fraction*(.1 if j == 1 else ds)
            try:
                y, new, row = trial(q, x+step*direction, direction, st)
            except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError):
                continue
            length = np.linalg.norm(y-x)
            if length >= .99*step and (j == 1 or length < 1.55*step):
                break
        else:
            return rows, points, None
        direction = (y-x)/length
        rows.append(row)
        points.append(y)
        if j >= 2 and y[0] < x[0]:
            return rows, points, j-1
        if y[0] > 79.99:
            return rows, points, None
        x, st = y, new
    return rows, points, None


def refine(q, rows, points, j, step):
    """Refit a parabola on successive transverse planes, then solve on either side."""
    x, row = points[j], rows[j]
    st = unpack(x, SimpleNamespace(mu_c=row["mu_c"], mt=row["mt"]))[1]
    tangent = points[j+1]-points[j-1]
    tangent /= np.linalg.norm(tangent)
    levels = []
    for mult in (1., .4, .125, .04, .0125):
        h = step*mult
        left, right = [trial(q, x+s*h*tangent, tangent, st) for s in (-1., 1.)]
        a, b, c = left[2]["alpha"], row["alpha"], right[2]["alpha"]
        second = a+c-2*b
        if second >= 0:
            raise ArithmeticError("No local maximum in correction")
        offset = h*(a-c)/(2*second)
        if abs(offset) > 2*h:
            raise ArithmeticError("Extrapolating outside turn")
        x, st, row = trial(q, x+offset*tangent, tangent, st)
        rate = (right[2]["mu_f"]-left[2]["mu_f"])/(2*h)
        levels.append(dict(h=h, curvature=second/h**2, offset=offset, rate=rate, left=a, center=b,
                           right=c, **row))
    solutions = []
    direction = np.zeros_like(x)
    direction[0] = 1.
    a = row["alpha"]
    for h in (.5, .25):
        left, right = [trial(q, x+s*h*tangent, tangent, st) for s in (-1., 1.)]
        goal = (a+max(left[2]["alpha"], right[2]["alpha"]))/2
        if a-goal < 1.e-10:
            raise ArithmeticError("Unresolved one-sided level")
        both = []
        for seed, near, _ in (left, right):
            fixed_alpha = seed.copy()
            fixed_alpha[0] = 80*goal
            z, state, r = trial(q, fixed_alpha, direction, near)
            if abs(z[0]/80-goal) > 1.e-10:
                raise ArithmeticError("Incorrect slice")
            both.append((z, state, r))
        d = np.linalg.norm(both[0][0]-both[1][0])
        if d < h*.25 or (both[0][0]-x)@tangent >= 0 or (both[1][0]-x)@tangent <= 0:
            raise ArithmeticError("Slice returned the same branch")
        for side, (z, state, r) in enumerate(both):
            solutions.append((dict(h=h, side=side, distance=d, target=goal, **r), state))
    return levels, st, solutions


def trace(info):
    root, name, nu, start, length, size, ds, order = info
    source = root/"nested"/name
    p = configuration(name, 6, root/"qmc")[0]
    level = {512: 0, 1024: 1}[size]
    r, = [r for r in read(source/"steps.csv") if int(r["level"]) == level
          and float(r["nu"]) == nu and int(r["start"]) == start]
    with np.load(source/"states.npz", allow_pickle=False) as z:
        st = State(nu-float(r["shift"])/p.w, float(r["mu_c"]), float(r["mt"]),
                   z[str(level)][int(r["index"])])
    q = GridControl(p, nu, size, length, order)
    info = dict(model=name, nu=nu, start=start, length=length, size=size, arc_step=ds, order=order)
    rows, points, j = walk(q, st, ds)
    if abs(rows[0]["mu"]-float(r["mu"])) > .0001:
        raise ArithmeticError("Initial state changed")
    brief = dict(**info, steps=len(rows), peak=max(r["alpha"] for r in rows))
    prefix = f"{name}_{nu:.1f}_{start}_{length}_{size}_{ds}_{order}"
    history = [dict(info, index=i, **r) for i, r in enumerate(rows)]
    if j is None:
        return dict(**brief, status="no turn"), history, [], [], {}
    try:
        levels, st, both = refine(q, rows, points, j, ds)
    except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as e:
        return dict(**brief, status=str(e)), history, [], [], {}
    ref = levels[-1]
    states = {prefix: st.sigma}
    branches = []
    for i, (row, state) in enumerate(both):
        key = prefix+"_b"+str(i)
        states[key] = state.sigma
        branches.append(dict(info, index=key, vf=state.vf, **row))
    result = dict(**brief, status="ok", alpha=ref["alpha"], mu=ref["mu"], vf=st.vf,
                  mu_c=ref["mu_c"], mt=ref["mt"], curvature=ref["curvature"],
                  drift=abs(ref["alpha"]-levels[-2]["alpha"]), index=prefix)
    return result, history, [dict(info, **r) for r in levels], branches, states


def sources(root):
    cases = []
    for row in json.loads((root/"bridge/history.json").read_text()):
        if not row["completed"]:
            if row["level"] != 2:
                raise ValueError("Expected a 6 to 12 transition")
            cases.append((row["model"], row["nu"], row["start"], 12))
    for row in json.loads((root/"radial/failures.json").read_text()):
        if row["length"] != 6 or row["order"] != 160:
            raise ValueError("Unexpected radial failure")
        cases.append((row["model"], row["nu"], row["start"], 0))
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("Need distinct failures")
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--sizes", type=int, nargs="+", default=[512, 1024])
    ap.add_argument("--steps", type=float, nargs="+", default=[2., 1.])
    ap.add_argument("--target", type=int, choices=(0, 12))
    ap.add_argument("--order", type=int, default=160)
    a = ap.parse_args()
    if (not 1 <= a.workers <= 8 or not set(a.sizes) <= {512, 1024} or a.order < 40
            or any(not .05 <= step <= 5 for step in a.steps)):
        ap.error("Invalid grid")
    base = sources(a.root)
    targets = [row for row in base if (not a.models or row[0] in a.models)
               and (a.target is None or row[3] == a.target)]
    if not targets or (a.models and set(a.models) != {r[0] for r in targets}):
        raise ValueError("No matching trajectories")
    paths = [a.root/"bridge/history.json", a.root/"radial/failures.json"]
    paths += [a.root/"nested"/r[0]/f for r in targets for f in ("steps.csv", "states.npz")]
    jobs = [(a.root, *r, size, step, a.order) for r in targets for size in a.sizes for step in a.steps]
    prepare(a.out, inputs={str(f): digest(f) for f in set(paths)}, sizes=a.sizes, steps=a.steps,
            order=a.order, workers=a.workers, targets=targets, rng=None)
    summaries, histories, levels, pairs, states = [], [], [], [], {}
    with ProcessPoolExecutor(a.workers) as pool:
        for summary, trace_rows, turns, roots, saved in pool.map(trace, jobs):
            print(*(summary[k] for k in ("model", "nu", "length", "size", "arc_step", "status", "steps")),
                  summary.get("alpha"), flush=True)
            if saved.keys() & states.keys():
                raise ValueError("Duplicate trajectory")
            histories.extend(trace_rows)
            summaries.append(summary)
            levels.extend(turns)
            pairs.extend(roots)
            states.update(saved)
    json_dump(a.out/"summary.json", summaries)
    write_csv(a.out/"arcs.csv", histories)
    if states:
        write_csv(a.out/"turns.csv", levels)
        write_csv(a.out/"pairs.csv", pairs)
        np.savez_compressed(a.out/"states.npz", **states)


if __name__ == "__main__":
    main()
