"""Two interpolated THF bath levels per component. ED, CT-HYB and rational IPT."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np

from cascade_science.bath import hybridization
from cascade_science.cthyb import discrete_bath, simulate
from cascade_science.ipt_reference import moment, pair_min
from cascade_science.thf_reference import Problem as LatticeProblem, State
from cascade_science.two_pole import Problem, compress
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_cthyb import describe
from science_ipt_runs import CONTROL, KB, digest, prepare
from science_ipt_weights import write_csv


def sources(root, qmc, targets):
    path = root/"axis2/control"
    cfg = json.loads((path/"run.json").read_text())["settings"]
    p, lat, hashes = configuration(CONTROL, 6, qmc)
    if (cfg["source_sha256"] != hashes or cfg["model"] != CONTROL or cfg["length"] != 6
            or cfg["parameters"] != asdict(p) or cfg["convention"] != "bare" or cfg["size"] != 512
            or cfg["gamma"] != 1 or abs(cfg["beta"]*11.6*KB-1) > 1.e-10):
        raise ValueError("Wrong control inputs")
    lattice = LatticeProblem(p, lat, cfg["beta"], cfg["size"], 1., "bare")
    rows = {float(r["nu"]): r for r in read(path/"axis.csv")}
    for nu in targets:
        row = rows[nu]
        if row["converged"] != "True":
            raise ArithmeticError("Unconverged starting bath")
        file = path/f"nu_{nu:+.4f}.npz"
        mu, mc, shift = (float(row[k]) for k in ("mu_f", "mu_c", "shift"))
        with np.load(file) as f:
            z = f["z"]
            state = State(float(f["vf"]), float(f["mu_c"]), float(f["mt"]), f["sigma"])
            if not np.array_equal(z, lattice.grid.z) or not np.isfinite(state.sigma).all():
                raise ValueError("Inconsistent Matsubara grid or self-energy")
            _, replay = lattice.step(nu, state)
            if (max(replay["ds"], 40*replay["dvf"]) > 3.e-7 or replay["charge_error"] > 1.e-8
                    or any(abs(replay[k]-float(row[k])) > 1.e-7
                           for k in ("mu_f", "mu_c", "shift", "nf", "pair"))):
                raise ArithmeticError("Matsubara replay failed")
            level = mu-7*p.u*float(f["vf"])/8
            delta, green, _ = hybridization(lat, z, mc, cfg["gamma"], level, f["sigma"])
        if abs(green[0]-complex(float(row["gf0_re"]), float(row["gf0_im"]))) > 1.e-10:
            raise ArithmeticError("Saved bath failed replay")
        yield (dict(nu=nu, mu=mu, shift=shift, u=p.u, beta=cfg["beta"], mass=lat.variance,
                    full_n=float(row["nf"]), full_D=float(row["pair"]), digest=digest(file)),
               z, delta)


def measure(s, ed, z, seed, a, label):
    bath = discrete_bath(s.beta, s.bath.energy, np.sqrt(s.bath.weight), a.intervals)
    r = simulate(s.beta, s.u, s.mu, bath, flavors=8, seed=seed, chains=a.chains, warm=a.warm,
                 blocks=a.blocks, draws=a.draws, skip=a.skip, frequencies=len(z), workers=a.workers)
    np.savez_compressed(a.out/f"nu_{label['nu']:+.4f}.npz", samples=r.samples, green=r.green,
                        acceptance=r.acceptance, z=z, bath=bath)
    values = np.concatenate((r.samples, r.green.real, r.green.imag), axis=2)
    mean, se, ratio, change, change_se = describe(values)
    g = ed.green(z)
    exact = np.r_[ed.n, ed.pair, ed.order, g.real, g.imag]
    keys = ["n", "D", "order"]+[f"{part}{j}" for part in ("re", "im") for j in range(len(z))]
    return [dict(**label, seed=seed, key=k, exact=x, value=y, se=err, z=(y-x)/err if err else None,
                 split_r=ratio[j], change=change[j], se_change=change_se[j])
            for j, (k, x, y, err) in enumerate(zip(keys, exact, mean, se, strict=True))]


def closure(s, ed, source, label):
    n = source["full_n"]
    starts = dict(ed=(ed.n, moment(ed.n, ed.pair, 1.)), full=(n, moment(n, source["full_D"], 1.)),
                  half=(.5, .25), high=(.9, 1.), low=(.4, 1.))
    roots = []
    results = []
    for key, start in starts.items():
        q, calls = s.fixed(start)
        error = max(abs(q.residual))
        root = None
        if error < 1.e-9:
            state = np.array([q.n, q.c])
            for i, prev in enumerate(roots):
                if max(abs(prev-state)) < 1.e-7:
                    root = i
                    break
            if root is None:
                root = len(roots)
                roots.append(state)
        results.append(dict(**label, start=key, calls=calls, residual=error, root=root,
                            n=q.n, pair=q.pair, c=q.c, margin=q.pair-pair_min(q.n),
                            error_n=q.n-ed.n, error_pair=q.pair-ed.pair))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--targets", type=float, nargs="+")
    ap.add_argument("--ct", action="store_true")
    for key, value in dict(seed=2710001, intervals=32768, chains=16, workers=3,
                           warm=8000, blocks=48, draws=1000, skip=64).items():
        ap.add_argument("--"+key, type=int, default=value)
    a = ap.parse_args()
    if a.blocks < 4 or a.blocks % 2 or a.chains < 2 or not 1 <= a.workers <= a.chains:
        ap.error("Check independent chain dimensions")
    defaults = [0., .9, 1.8, 2., 3.3] if a.ct else (np.arange(39)/10).tolist()
    ts = a.targets or defaults
    indices = [7] if a.ct else [7, 1, 31, 127]
    data = list(sources(a.root, a.root/"qmc", ts))
    prepare(a.out, axis="control", inputs=[s for s, _, _ in data], indices=indices,
            parameters={k: v for k, v in vars(a).items() if k not in ("out", "root")})
    tables = {k: [] for k in ("exact", "fixed", "oracle", "ct")}
    for j, (source, z, delta) in enumerate(data):
        nu = source["nu"]
        for k in indices:
            ix = [0, k]
            bath = compress(z[ix], delta[ix])
            s = Problem(8, source["beta"], source["u"], source["mu"], bath)
            ed = s.exact()
            error = abs(bath.delta(z)-delta)
            mask = np.ones(len(z), bool)
            mask[ix] = False
            label = dict(nu=nu, k=k)
            hf = 7*s.u*(ed.n-.5)-s.mu
            expected = hf**2+sum(bath.weight)+moment(ed.n, ed.pair, s.u)
            record = dict(**label, **{a: b for a, b in source.items() if a != "nu"}, e0=bath.energy[0],
                          e1=bath.energy[1], v0=np.sqrt(bath.weight[0]), v1=np.sqrt(bath.weight[1]),
                          condition=bath.condition, mass_fraction=sum(bath.weight)/source["mass"],
                          anchor_error=max(error[ix]), heldout=max(error[mask]),
                          heldout_rel=np.linalg.norm(error[mask])/np.linalg.norm(delta[mask]),
                          n=ed.n, pair=ed.pair, margin=ed.pair-pair_min(ed.n), order=ed.order,
                          green0_real=ed.green(z[0]).real, green0_imag=ed.green(z[0]).imag,
                          norm=ed.weight.sum()-1, first=ed.weight @ ed.energy-hf,
                          second=ed.weight @ ed.energy**2-expected)
            tables["exact"].append(record)
            if a.ct:
                batch = measure(s, ed, z[:4], a.seed+j, a, label)
                tables["ct"].extend(batch)
                print(nu, "z(n,D,k,ReG0,ImG0)", *(round(batch[i]["z"], 4) for i in (0, 1, 2, 3, 7)),
                      flush=True)
            else:
                for name, shift in [("bare", source["shift"]), ("local", 0.)]:
                    trial = replace(s, shift=shift)
                    group = dict(**label, convention=name)
                    table = trial.check(ed, z[:8])
                    tables["oracle"].append(dict(**group, **table))
                    tables["fixed"].extend(closure(trial, ed, source, group))
                print(nu, k, round(ed.n, 7), round(ed.pair, 7), round(source["full_n"]-ed.n, 7),
                      *(round(r["diff"], 6) for r in tables["oracle"][-2:]), flush=True)
    for name, rows in tables.items():
        if rows:
            write_csv(a.out/(name+".csv"), rows)


if __name__ == "__main__":
    main()
