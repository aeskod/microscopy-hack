"""Revisit unsuccessful IPT continuations with an independent nonlinear solver.

Never amend the first sweep or infer which branch a failed iteration would have selected.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from cascade_science.thf_reference import Problem, State
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_folds import correct, pack, unpack
from science_ipt_runs import KB, digest, json_dump, prepare
from science_ipt_weights import write_csv


def fixed(problem, nu, state):
    x = pack(nu, state)
    tangent = np.zeros_like(x)
    tangent[0] = 1
    y, near, result = correct(problem, x, tangent, state)
    _, answer = unpack(y, near)
    _, test = problem.step(nu, answer)
    if (abs(result["nu"]-nu) > 1.e-10 or max(test["ds"], 40*test["dvf"]) > 3.e-7
            or test["charge_error"] > 1.e-8 or max(answer.sigma.imag) >= 0):
        raise ArithmeticError("Postcondition failed")
    return State(answer.vf, test["mu_c"], test["mt"], answer.sigma), dict(test, calls=result["calls"])


def continue_to(problem, source, goal, state):
    """Charge continuation, halving on a failed corrector."""
    x, h, steps, calls = source, np.sign(goal-source)*min(.05, abs(goal-source)), 0, 0
    if abs(source-goal) < 1.e-10:
        out, result = fixed(problem, goal, state)
        return out, dict(result, steps=1)
    while abs(goal-x) > 1.e-10 and steps < 100:
        if abs(h) > abs(goal-x):
            h = goal-x
        try:
            updated, result = fixed(problem, x+h, state)
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            if abs(h) <= .001:
                raise ValueError(f"Failed from filling {x:.6g} toward {goal}") from exc
            h *= .5
            continue
        x, state = x+h, updated
        steps += 1
        calls += result["calls"]
        h *= min(1.4, .05/abs(h))
    if abs(x-goal) > 1.e-10:
        raise RuntimeError("Continuation budget exhausted")
    return state, dict(result, steps=steps, calls=calls)


def jobs(src, qmc):
    cfg = json.loads((src/"run.json").read_text())["settings"]
    if (src/"axis.csv").exists():
        p, lat, hashes = configuration(cfg["model"], cfg["length"], qmc)
        if cfg["source_sha256"] != hashes or cfg["parameters"] != asdict(p):
            raise ValueError("Changed parameters")
        problem = Problem(p, lat, cfg["beta"], cfg["size"], cfg["gamma"], cfg["convention"])
        targets = json.loads((src/"attempts.json").read_text())["failed"]
        success = [float(r["nu"]) for r in read(src/"axis.csv")]
        for nu in targets:
            paths = [(nu, path) for path in sorted(src.glob(f"miss_{nu:+.4f}_*.npz"))]
            for values in ([x for x in success if x < nu], [x for x in success if x > nu]):
                if values:
                    x = min(values, key=lambda x: abs(x-nu))
                    paths.append((x, src/f"nu_{x:+.4f}.npz"))
            points = []
            for x, path in paths:
                with np.load(path, allow_pickle=False) as z:
                    state = State(float(z["vf"]), float(z["mu_c"]), float(z["mt"]), z["sigma"])
                    points.append((x, path.stem, state))
            yield cfg["model"], problem, nu, points
    else:
        rows = {(r["model"], float(r["nu"])): r for r in read(src/"atlas.csv")}
        for name, status in json.loads((src/"status.json").read_text()).items():
            if not status["missing"]:
                continue
            p, lat, inputs = configuration(name, cfg["length"], qmc)
            if status["parameters"] != asdict(p) or any(cfg["source_hashes"][k] != v for k, v in inputs.items()):
                raise ValueError("Archive source changed")
            problem = Problem(p, lat, 1/(KB*11.6), cfg["size"], cfg["gamma"])
            with np.load(src/(name+".npz"), allow_pickle=False) as z:
                states = {}
                for x, sigma in zip(z["nu"], z["sigma"], strict=True):
                    r = rows[name, x]
                    states[x] = State(x-float(r["shift"])/p.w, float(r["mu_c"]), float(r["mt"]), sigma)
            for nu in status["missing"]:
                points = []
                for side in (-1, 1):
                    available = [x for x in states if (x-nu)*side > 0]
                    if available:
                        x = min(available, key=lambda x: abs(x-nu))
                        points.append((x, f"from_{x:.1f}", states[x]))
                yield name, problem, nu, points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    a = parser.parse_args()
    hashes = {str(src): {f.name: digest(f) for f in src.glob("*") if f.suffix in (".csv", ".json", ".npz")}
              for src in a.inputs}
    prepare(a.out, sources=hashes, initial_step=.05, rng=None)
    results, errors, missing = [], [], []
    for src in a.inputs:
        for name, problem, nu, attempts in jobs(src, a.qmc):
            before = len(results)
            for source, tag, state in attempts:
                key = dict(series=src.name, model=name, target=nu, start=tag)
                try:
                    out, r = continue_to(problem, source, nu, state)
                except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as e:
                    errors.append(dict(**key, error=str(e)))
                    continue
                path = a.out/f"root_{len(results)}.npz"
                np.savez_compressed(path, nu=nu, z=problem.grid.z, **vars(out))
                results.append(dict(**key, file=path.name, **r))
            print(src.name, name, nu, [(round(r["mu"], 6), round(r["margin"], 7))
                  for r in results[before:]], flush=True)
            if before == len(results):
                missing.append(dict(series=src.name, model=name, target=nu))
    if results:
        write_csv(a.out/"solutions.csv", results)
    json_dump(a.out/"status.json", dict(errors=errors, missing=missing))


if __name__ == "__main__":
    main()
