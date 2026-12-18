"""Continue independent equilibrium roots to the same b-function width as each atlas map."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cascade_science.thermal_filter import midpoint
from science_ipt_axis import configuration
from science_ipt_eta_axis import AtomicAxis
from science_ipt_line_axis import seeds, transport
from science_ipt_nested import BETA, solve
from science_ipt_row_evidence import LIMIT, SCALES, match, read, state
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv

PAIRS = (("cpu", "eighth"), ("cpu", "fp64"), ("half", "quarter"), ("sixteenth", "narrow"))
WIDTH = {"sixteenth": .125, "narrow": .0625}


class RowAxis(AtomicAxis):
    """Keep the filling in the residual record used by the Newton corrector."""

    def step(self, nu, state):
        new, row = super().step(nu, state)
        return new, dict(nu=nu, **row)


def trajectory(q, nu, st, mass, grid):
    st = transport(st, BETA, mass, q)
    for eta in grid:
        q.eta = float(eta)
        st, mode, n = solve(q, nu, st, mass)
        _, r = q.step(nu, st)
        if max(40*r["dvf"], r["ds"]) > 3.e-7 or r["charge_error"] > 1.e-8 or r["max_imag"] > 0:
            raise ArithmeticError("Posterior root check")
        mass, z = r["moment"], q.grid.z
        x = r["mu_f"]-7*q.model.u*st.vf/8
        gf, _ = q.lattice.green(z+x-st.sigma, z+r["mu_c"]+1j*q.broadening)
        sm, _ = midpoint(gf, BETA, 8, 16)
        fft = -BETA/np.pi*q.grid.tau(gf, -x, x*x+q.lattice.variance+mass)[q.grid.size]
        if abs(fft-sm) > 1.e-7 or abs(q.grid.occ(gf)-r["nf"]) > 1.e-9:
            raise ArithmeticError("Inconsistent central signal or charge")
        yield dict(**r, mode=mode, calls=n, midpoint=sm, delta_midpoint=fft-sm), st


def compute(job):
    folder, root, name, keys, size, count = job
    p, lattice, sources = configuration(name, 6, root/"qmc")
    initial, paths = seeds(root, name, p, False)
    q = RowAxis(p, lattice, BETA, size)
    grid = np.linspace(0., .25, count+1)
    rows, failed, fields = [], [], []
    for nu, j, st, mass in initial:
        if nu not in keys:
            continue
        mark = dict(name=name, nu=nu, start=j)
        try:
            for data, s in trajectory(q, nu, st, mass, grid):
                rows.append(dict(mark, index=len(fields), **data))
                fields.append(s.sigma)
        except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as e:
            failed.append(dict(**mark, eta=q.eta, error=str(e)))
    path = folder/f"{name}.npz"
    np.savez_compressed(path, sigma=np.array(fields))
    return rows, failed, dict(**sources, **paths), digest(path)


def select(root, inputs):
    seen, targets = set(), defaultdict(set)
    for r in read(root/"impact_all/states.csv", inputs):
        if (r["setting"] != "primary" or (r["left"], r["right"]) not in PAIRS or
                r["verified"] != "True"):
            continue
        if float(r["transport"]) > float(r["resolution"]):
            key = (r["left"], r["right"], r["model"], float(r["nu"]))
            if key in seen:
                raise ValueError("Repeated impact state")
            seen.add(key)
            targets[key[2]].add(key[3])
    maps = {}
    for r in read(root/"resolution_full02/states.csv", inputs):
        nu, name = float(r["nu"]), r["model"]
        if nu == 2.9:
            targets[name].add(nu)
        if r["verified"] == "True" and r["level"] in set(sum(PAIRS, ())):
            maps[r["level"], name, nu] = state(r)
    return sorted(seen), targets, maps


def attribute(seen, maps, rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["name"], r["nu"], r["eta"]].append(r)
    for a, b, name, nu in seen:
        for physical in (False, True):
            sets = [groups[name, nu, WIDTH.get(key, .25) if physical else 0.] for key in (a, b)]
            values = [np.array([state(r) for r in s]).reshape(-1, 3) for s in sets]
            for scale in SCALES:
                results = []
                for key, roots, v in zip((a, b), sets, values, strict=True):
                    x = maps[key, name, nu]
                    i = match(x, x, v, scale)[1]
                    results.append(roots[i] if i >= 0 else None)
                r, s = results
                if r is None or s is None:
                    status = "none" if r is s else "left" if r else "right"
                elif r["start"] == s["start"]:
                    status = "same"
                elif max(abs(state(r)-state(s))/LIMIT) > 2*scale:
                    status = "different"
                else:
                    status = "overlap"
                item = dict(left=a, right=b, name=name, nu=nu, eta_matched=physical, scale=scale,
                            status=status, count_a=len(sets[0]), count_b=len(sets[1]))
                for key, z in zip(("a", "b"), results, strict=True):
                    for field in ("start", "mu_c", "nf", "midpoint", "margin", "eta"):
                        item[field+"_"+key] = z[field] if z else None
                yield item


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--size", type=int, choices=(512, 1024, 2048), default=1024)
    ap.add_argument("--count", type=int, choices=(4, 8, 16), default=4)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    inputs = {}
    seen, targets, maps = select(args.root, inputs)
    prepare(args.out, inputs=inputs, limits=LIMIT.tolist(), pairs=PAIRS, seed=None,
            beta=BETA, nu=2.9, length=6, gamma=1., size=args.size, workers=args.workers,
            scales=SCALES, eta=np.linspace(0., .25, args.count+1).tolist())
    rows, failed, manifest, states = [], [], {}, {}
    jobs = [(args.out, args.root, k, v, args.size, args.count) for k, v in sorted(targets.items())]
    print("Keys", len(seen), len(jobs), sum(map(len, targets.values())), flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(compute, jobs)):
            block, failures, sources, sha = result
            states[jobs[i][2]] = sha
            manifest.update(sources)
            rows.extend(block)
            failed.extend(failures)
            if i % 10 == 0:
                print(i, len(rows), len(failed), flush=True)
    json_dump(args.out/"sources.json", manifest)
    json_dump(args.out/"failed.json", failed)
    json_dump(args.out/"states.json", states)
    write_csv(args.out/"roots.csv", rows)
    tests = list(attribute(seen, maps, rows))
    write_csv(args.out/"classifications.csv", tests)
    for pair in PAIRS:
        for physical in (False, True):
            q = [r for r in tests if r["eta_matched"] == physical and r["scale"] == 1.
                 and (r["left"], r["right"]) == pair]
            print(pair, physical, Counter(r["status"] for r in q),
                  "at 2.9", Counter(r["status"] for r in q if r["nu"] == 2.9))
    print(len(rows), len(failed), "worst S", max(abs(r["delta_midpoint"]) for r in rows))


if __name__ == "__main__":
    main()
