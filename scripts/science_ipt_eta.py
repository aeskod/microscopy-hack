"""Resolve the continuum effect of eta acting only in the atomic interpolation term."""
import argparse
import json
from pathlib import Path

import numpy as np

from cascade_science.atomic_chain import Chain
from cascade_science.ipt_contour import Line
from cascade_science.ipt_contour_root import Equilibrium
from cascade_science.ipt_reference import atomic_inverse
from cascade_science.radial_gpu import channels
from science_ipt_ctcheck import read
from science_ipt_line import references, rules
from science_ipt_runs import KB, digest, json_dump, prepare
from science_ipt_weights import write_csv


class Broadened(Equilibrium):
    eta = 0.

    def dynamic(self, nu, x):
        v = super().dynamic(nu, x)
        chain = Chain.build(self.line.beta, self.model.u, v.mu)
        v.den = chain.correction(self.line.z, v.mt+v.offset, self.eta)
        return v


def relative(a, b):
    return np.linalg.norm(a-b)/np.linalg.norm(b)


def series(q, high, kernel, entry, initial, etas, controls):
    nu = float(entry["nu"])
    x, s, signal = initial
    z = q.line.z
    q.eta = 0.
    root = q.evaluate(nu, x, s, steps=1)
    if max(abs(root.residual)) > controls["static_tol"]*1.01 or root.diag["ds"] > controls["tol"]*1.1:
        raise ArithmeticError("Original contour state not reproduced")
    u = q.model.u
    mass = root.eq.mass
    chain = Chain.build(q.line.beta, u, root.eq.mu)
    x0, s0, jac = x, s, None
    rows, fields = [], []
    error = None
    for eta in etas:
        q.eta = eta
        fixed = q.dynamic(nu, x0)
        trial, info, _ = fixed.step(s0)

        zi = z+1j*eta
        ref = atomic_inverse(zi, q.line.beta, u, fixed.mu)-(zi+fixed.mt+fixed.offset)
        if max(abs(fixed.den-ref)) > 2.e-8 or fixed.den.imag.min() < -1.e-13:
            raise ArithmeticError("Failed independent check of the atomic chain")
        diff = chain.drift(z, eta)
        if np.max(abs(root.eq.den-fixed.den-diff)) > 1.e-9:
            raise ArithmeticError("Drift identity")
        a0, _, _ = root.eq.step(s0)
        fixed_change = abs(trial-a0).max()
        bound = np.max(abs(diff))*mass/q.line.height**2
        if fixed_change > bound+2.e-8:
            raise ArithmeticError("Frozen update bound beyond numerical allowance")
        try:
            a, log, jac = q.solve(nu, x, s, jac=jac, **controls)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            try:
                a, log, jac = q.solve(nu, x, s, **controls)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as retry:
                error = dict(nu=nu, start=int(entry["start"]), eta=eta, reason=str(exc), retry=str(retry))
                break
        x, s = a.x, a.s
        v = high.traces(z+a.eq.shift-a.s, z+a.eq.mc+1j*a.eq.gamma)
        z1 = channels(v)
        values = -(kernel@z1).imag
        f, c3, cross, plus, minus = values.T
        trace = np.array([4*f, 2*(2*c3+plus+minus)])
        low = min(plus.min(), minus.min(), ((f+c3-np.hypot(f-c3, np.sqrt(2.)*cross))/2).min())
        tr = [v[:, 0], .5*(v[:, 1]+v[:, 2])]
        kdiff = np.max(abs(np.array([a.g, a.gc])-tr))
        check = a.record()
        if check["excess"] > 0 or kdiff > 1.e-8 or low < -1.e-11:
            raise ArithmeticError("Failure of sign or k check")
        actual = Chain.build(q.line.beta, u, a.eq.mu)
        row = dict(nu=nu, start=int(entry["start"]), ref=int(entry["ref"]), eta=eta,
                   mu0=root.eq.mu, v0=chain.bath_mass, v=actual.bath_mass, max_drift=max(abs(diff)),
                   q0=info["q"], frozen=fixed_change, bound=bound, steps=len(log), low=low, kdiff=kdiff,
                   inner=sum(r["iterations"] for r in log), static=max(abs(a.residual)),
                   atomic_error=max(abs(fixed.den-ref)), dmu=a.eq.mu-root.eq.mu, dmf=a.eq.mf-root.eq.mf,
                   dn=a.eq.n-root.eq.n, dpair=a.eq.pair-root.eq.pair, change=max(abs(s-s0)),
                   df=relative(trace[0], signal[0]), dc=relative(trace[1], signal[1]),
                   dsig=relative(trace[0]+.1*trace[1], signal[0]+.1*signal[1]),
                   **check)
        rows.append(row)
        fields.append((x, s, trace))
    return rows, fields, error


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("--targets", nargs="+", type=float)
    ap.add_argument("--eta", nargs="+", type=float, default=[.0625, .125, .25])
    a = ap.parse_args()
    if (not all(0 < x <= 1 for x in a.eta) or a.eta != sorted(set(a.eta))
            or (a.targets and len(set(a.targets)) != len(a.targets))):
        ap.error("Use distinct targets and increasing finite atomic broadenings")
    cfg = json.loads((a.baseline/"run.json").read_text())["settings"]
    p, ref, hashes, _, _, bias = references(Path(cfg["axis"]))
    if hashes != cfg["inputs"] or cfg["temperature"] != ref["temperature"] or cfg["length"] != ref["length"]:
        raise ValueError("Mismatch with the original reference")
    jobs = [r for r in read(a.baseline/"roots.csv") if a.targets is None or float(r["nu"]) in a.targets]
    if not jobs or (a.targets and {float(x["nu"]) for x in jobs} != set(a.targets)):
        raise ValueError("Missing original states")
    for name in ["run.json", "roots.csv", "failed.json"]:
        path = a.baseline/name
        hashes[str(path)] = digest(path)
    for r in jobs:
        path = a.baseline/r["file"]
        if digest(path) != r["sha256"] or r["passed"] != "True":
            raise ValueError("Baseline digest or convergence failure")
        hashes[str(path)] = r["sha256"]
    line = Line(**cfg["contour"])
    lat, high = rules(p, cfg["length"], cfg["radial"])
    q = Broadened(line, lat, p, order=cfg["tail"], edge=cfg["edge"])
    kernel = line.response(bias, beta=1/(KB*6.))
    prepare(a.out, inputs=hashes, baseline=str(a.baseline), eta=a.eta, controls=cfg["controls"],
            contour=cfg["contour"], length=cfg["length"], temperature=cfg["temperature"],
            targets=sorted({float(r["nu"]) for r in jobs}), streams=None)
    answers, failures = [], []
    for r in jobs:
        with np.load(a.baseline/r["file"], allow_pickle=False) as f:
            initial = f["x"], f["sigma"], f["trace"]
        rows, fields, error = series(q, high, kernel, r, initial, a.eta, cfg["controls"])
        if error:
            failures.append(error)
            print(error, flush=True)
        for row, (x, s, signal) in zip(rows, fields, strict=True):
            path = a.out/f'root{row["ref"]:03d}_eta{row["eta"]:.8g}.npz'
            np.savez_compressed(path, x=x, sigma=s, trace=signal, bias=bias)
            answers.append(dict(row, file=path.name, sha256=digest(path)))
            print(row["nu"], row["start"], row["eta"],
                  *[f"{row[k]:.4g}" for k in ("v0", "frozen", "dmu", "dn", "dsig")], flush=True)
    json_dump(a.out/"failed.json", failures)
    if not answers:
        raise ArithmeticError("No results")
    write_csv(a.out/"roots.csv", answers)
    print(len(jobs)*len(a.eta), len(answers), len(failures), flush=True)


if __name__ == "__main__":
    main()
