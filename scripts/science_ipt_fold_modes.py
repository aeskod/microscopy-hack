"""Locate simple turning points in the full THF equations with a variable k measure."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cascade_science.arclength import advance, extremum, fold_diagnostics, intersect
from cascade_science.ipt_reference import moment, pair_min
from cascade_science.ipt_mode import ModeDerivative
from cascade_science.ipt_response import Equation, Perturbation, pack
from cascade_science.thf_reference import State
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_mesh_turn import GridControl, sources
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv

SCALE = 40.


class Evaluation(Equation):
    def __init__(self, cfg, y, h):
        self.alpha = float(y[-1]/SCALE)
        if not -.5 < self.alpha < 1.5:
            raise ArithmeticError("Far outside the segment")
        cfg.lat.alpha = self.alpha
        self.h = h
        super().__init__(cfg.q, cfg.nu, y[:-1])

    def matrix(self):
        lat = self.problem.lattice
        lat.alpha = self.alpha
        diff = ModeDerivative(self, self.h)
        dgf, dgc = np.subtract(lat.right.green(self.f, self.c), lat.left.green(self.f, self.c))
        extra = Perturbation(dgf, dgc, lat.right.variance-lat.left.variance)
        da = diff.apply(np.zeros_like(self.x), extra=extra)[0][0]
        return np.column_stack((diff.matrix(), da/SCALE))

    def record(self, pt):
        return dict(mu=float(self.mu), mu_f=float(self.mu-self.hf), mu_c=float(self.state.mu_c),
                    mt=float(self.state.mt), vf=float(self.state.vf), n=float(self.n),
                    pair=float(self.pair), margin=float(self.pair-pair_min(self.n)),
                    moment=float(moment(self.n, self.pair, self.problem.model.u)),
                    max_imag=float(max(self.state.sigma.imag)), alpha=self.alpha,
                    tangent=float(pt.tangent[-1]/SCALE), residual=float(max(abs(self.r))), calls=pt.calls)


def solve(job):
    root, name, nu, start, length, size, ds, order, h, budget = job
    p = configuration(name, 6, root/"qmc")[0]
    src = root/"nested"/name
    level = {512: 0, 1024: 1}[size]
    r, = [r for r in read(src/"steps.csv") if int(r["level"]) == level
          and float(r["nu"]) == nu and int(r["start"]) == start]
    with np.load(src/"states.npz", allow_pickle=False) as z:
        st = State(nu-float(r["shift"])/p.w, float(r["mu_c"]), float(r["mt"]),
                   z[str(level)][int(r["index"])])
    cfg = GridControl(p, nu, size, length, order)

    def problem(y):
        return Evaluation(cfg, y, h)

    info = dict(model=name, nu=nu, start=start, length=length, size=size, arc_step=ds,
                order=order, derivative_step=h)
    key = f"{name}_{nu:.1f}_{start}_{length}_{size}"
    guess = np.r_[pack(st), 0.]
    axis = np.zeros_like(guess)
    axis[-1] = 1.
    point = intersect(problem, guess, axis)
    row = problem(point.y).record(point)
    if abs(row["mu"]-float(r["mu"])) > .0001 or abs(row["alpha"]) > 1.e-10:
        raise ArithmeticError("Different starting state")
    rows = [dict(info, index=0, step=0., cos=1., **row)]
    status = "budget"
    saved, mode = {}, {}
    proposed = ds
    for j in range(1, budget+1):
        try:
            nxt = advance(problem, point, proposed, cuts=14)
        except (ArithmeticError, ValueError) as exc:
            status = f"stopped: {exc}"
            break
        row = problem(nxt.y).record(nxt)
        rows.append(dict(info, index=j, step=float(np.linalg.norm(nxt.y-point.y)),
                         cos=float(nxt.tangent@point.tangent), **row))
        proposed = min(ds, 1.4*rows[-1]["step"])
        if point.tangent[-1] > 0 and nxt.tangent[-1] < 0:
            try:
                turn = extremum(problem, point, nxt)
            except (ArithmeticError, ValueError) as exc:
                status = f"bracket only: {exc}"
                break
            mode, v, w = fold_diagnostics(problem, turn, scale=SCALE)
            # Curvature from two independently re-solved planes with no use of left modes.
            b = min(.06, .25*rows[-1]["step"])
            a, c = [intersect(problem, turn.y+k*turn.tangent, turn.tangent).y[-1]
                    for k in (-b, b)]
            mode.update(check_step=b, check_curve=float((a+c-2*turn.y[-1])/(SCALE*b*b)))
            point = turn
            saved = {key+"_v": v, key+"_w": w, key+"_tangent": point.tangent}
            status = "turn"
            break
        if row["alpha"] >= 1.:
            t = (SCALE-point.y[-1])/(nxt.y[-1]-point.y[-1])
            point = intersect(problem, (1-t)*point.y+t*nxt.y, axis)
            if abs(point.y[-1]/SCALE-1.) > 1.e-10:
                raise ArithmeticError("Wrong endpoint")
            status = "arrived"
            break
        point = nxt
    saved[key] = point.y
    last = problem(point.y).record(point)
    result = dict(**info, status=status, steps=len(rows), key=key, **last, **mode)
    return result, rows, saved


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--sizes", type=int, nargs="+", default=[512])
    ap.add_argument("--target", type=int, choices=(0, 12))
    ap.add_argument("--step", type=float, default=4.)
    ap.add_argument("--order", type=int, default=160)
    ap.add_argument("--derivative", type=float, default=.001)
    ap.add_argument("--budget", type=int, default=120)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if (not 0 < a.workers <= 4 or not set(a.sizes) <= {512, 1024}
            or len(set(a.sizes)) != len(a.sizes) or not .05 <= a.step <= 12
            or not 1.e-6 < a.derivative <= .005 or a.order < 40 or a.budget < 1):
        ap.error("Invalid settings")
    targets = [r for r in sources(a.root) if (not a.models or r[0] in a.models)
               and (a.target is None or r[3] == a.target)]
    if not targets or (a.models and set(a.models) != {r[0] for r in targets}):
        ap.error("Unknown source")
    jobs = [(a.root, *row, size, a.step, a.order, a.derivative, a.budget)
            for row in targets for size in a.sizes]
    paths = [a.root/"bridge/history.json", a.root/"radial/failures.json"]
    paths += [a.root/"nested"/r[0]/f for r in targets for f in ("steps.csv", "states.npz")]
    prepare(a.out, inputs={str(f): digest(f) for f in set(paths)}, targets=targets, sizes=a.sizes,
            step=a.step, derivative=a.derivative, scale=SCALE, workers=a.workers, budget=a.budget,
            order=a.order, seed=None)
    arcs, results, saved = [], [], {}
    with ProcessPoolExecutor(a.workers) as pool:
        for outcome, rows, values in pool.map(solve, jobs):
            print(*(outcome[k] for k in ("key", "steps", "status", "alpha", "max_imag", "moment")),
                  outcome.get("smallest"), outcome.get("curvature"), flush=True)
            if saved.keys() & values.keys():
                raise ArithmeticError("Repeated key")
            arcs.extend(rows)
            results.append(outcome)
            saved.update(values)
            json_dump(a.out/(outcome["key"]+".json"), outcome)
            np.savez_compressed(a.out/(outcome["key"]+".npz"), **values)
    write_csv(a.out/"arcs.csv", arcs)
    json_dump(a.out/"summary.json", results)


if __name__ == "__main__":
    main()
