"""Locate the first cause of a failed four-step real-axis CPU/radial comparison at 6 K."""
import argparse
from pathlib import Path

import numpy as np

from cascade_science.radial_gpu import RealLattice, Integrator
from science_ipt_real_feedback import differences
from science_ipt_replay import setup
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv


class Trace:
    def __init__(self, lattice, other, origin, mode):
        self.lat, self.other = lattice, other
        self.origin, self.mode = origin, mode
        self.rows, self.states = [], []

    def green_sum(self, mu, sig, h, n, **kw):
        a = self.lat.green_sum(mu, sig, h, n, **kw)
        b = self.other.green_sum(mu, sig, h, n, **kw)
        self.rows.append(dict(origin=self.origin, mode=self.mode, phase=len(self.states),
                              call=len(self.rows), mu=mu, nu=a["nu"], charge=a["nu"]-1.8,
                              compare_nu=abs(a["nu"]-b["nu"]),
                              compare_dm=np.max(abs(a["dm"]-b["dm"])),
                              compare_g=np.max(abs(a["Gf"]-b["Gf"]))))
        return a

    def find(self, lat, target, sig, h, n, start, **kw):
        import dmft_ipt as cpu
        if lat is not self.lat or target != 1.8:
            raise ValueError("Incorrect recorder")
        self.states.append((sig.copy(), h.copy(), n, start))
        return cpu.find_mu(self, target, sig, h, n, start, **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", type=Path, default=Path("outputs/runs/wong6stock"))
    a = ap.parse_args()
    cfg, p, _ = setup(a.source)
    import dmft_ipt as cpu
    from ipt_gpu import _bind_solver
    if cfg["T"] != 6. or cfg["sample_len"] != 6:
        raise ValueError("Need the 6 K stock run")
    sources = {key: a.source/key/"nu_+1.80.npz" for key in ["cpu", "fp64"]}
    args = dict(T=6., dw=cfg["dw"], eta=cfg["eta"], maxit=4, mix=.2, sample_len=6, verbose=False)
    prepare(a.out, inputs={k: digest(v) for k, v in sources.items()}, options=args)
    rule = Integrator(p, length=6)
    w = cpu.grid(300., cfg["dw"])
    beta = 1/(6*cpu.KB)
    real = RealLattice(rule, w, beta, 1.)
    base = cpu.Lattice(*cpu.sample_BZ_direct(6), cpu.SBhamiltonian(), w, beta, 1.)
    traces, checks, shifts = [], [], []
    for key, path in sources.items():
        pair = []
        for mode, lat, other in [("stock", base, real), ("vertices", real, base)]:
            monitor = Trace(lat, other, key, mode)
            q = _bind_solver(Lattice=lambda *v: lat, find_mu=monitor.find)
            state = q(1.8, seed=str(path), **args)
            pair.append((monitor, state))
            traces.extend(monitor.rows)
            if len(monitor.states) != 5:
                raise ArithmeticError("Incorrect phase count")
        (a1, z1), (a2, z2) = pair
        delta = differences(z1, z2)
        checks.append(dict(origin=key, **delta))
        for i, (left, right) in enumerate(zip(a1.states, a2.states, strict=True), 1):
            start = [np.max(abs(x-y)) for x, y in zip(left, right, strict=True)]
            l, r = [[row for row in rec.rows if row["phase"] == i] for rec in (a1, a2)]
            entry = dict(origin=key, phase=i, initial_sigma=start[0], initial_h=start[1],
                         initial_n=start[2], initial_mu=start[3], stock_calls=len(l), vertex_calls=len(r),
                         final_mu=abs(l[-1]["mu"]-r[-1]["mu"]), stock_error=l[-1]["charge"],
                         vertex_error=r[-1]["charge"],
                         common_input_g=max(row["compare_g"] for row in l+r),
                         common_input_nu=max(row["compare_nu"] for row in l+r))
            print(key, i, *[f"{v:.6g}" for v in list(entry.values())[2:]], flush=True)
            shifts.append(entry)
    for name, table in [("search", traces), ("four", checks), ("phases", shifts)]:
        write_csv(a.out/(name+".csv"), table)
    json_dump(a.out/"maxima.json", {name: float(max(x[name] for x in traces))
                                    for name in ("compare_nu", "compare_g", "compare_dm")})


if __name__ == "__main__":
    main()
