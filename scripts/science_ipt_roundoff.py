"""Locate rounding errors in a *single* fixed-mu step using the actual CUDA FFT buffers."""
import argparse
import csv
from decimal import Decimal, localcontext
from math import comb
from pathlib import Path
import subprocess
import sys

import numpy as np

from cascade_science.ipt_reference import atomic_inverse
from science_ipt_replay import rel
from science_ipt_runs import ORIGINAL, ROOT, data_path, digest, model_env, prepare
from science_ipt_weights import write_csv


def direct(z, mu, beta, u):
    """80-digit reference by the original subtractions, sufficient for the selected range."""
    with localcontext() as ctx:
        ctx.prec = 80
        x, y, a, b, u = [Decimal.from_float(float(v)) for v in (z.real, z.imag, mu, beta, u)]
        p = [comb(8, k)*(-b*(u*(k-4)**2/2-a*(k-4))).exp() for k in range(9)]
        total = sum(p)
        p = [v/total for v in p]
        n = sum(k*v for k, v in enumerate(p))/8
        d = sum(k*(k-1)*v for k, v in enumerate(p))/56
        c = 7*u*u*(n+6*d-7*n*n)
        gr, gi = Decimal(0), Decimal(0)
        for k in range(8):
            r = x+a-u*(2*k-7)/2
            w = ((8-k)*p[k]+(k+1)*p[k+1])/8/(r*r+y*y)
            gr += w*r
            gi -= w*y
        t = gr*gr+gi*gi
        sr, si = x+a-7*u*(n-Decimal(".5"))-gr/t, y+gi/t
        t = sr*sr+si*si
        return complex(float(c*sr/t), float(-c*si/t))


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def examine(w, sig, row, lat):
    import dmft_ipt as cpu
    import ipt
    from ipt_gpu import resident
    vc, nf, mu = [float(row[k]) for k in ("vc", "nf_in", "mu")]
    u, beta, z = cpu.U, lat.beta, w+.25j
    dm = np.diag([.5+vc/16]*8+[nf]*4).astype(complex)
    h = cpu.mean_field_terms({"up": dm, "down": dm}, "up")
    g = lat.green_sum(mu, sig, h, nf, full_c=True)
    sc, diag = cpu._ipt_consistent(g["Gf"], sig, mu, nf, g["nf"], w, beta, .25)
    base = 1/g["Gf"]-mu+u*(nf-.5)*7+sig
    rho = np.maximum(-(1/(base+diag["mut"])).imag/np.pi, 0.)
    s2 = ipt.sigma2(rho, w, beta, u, 8)
    inv = atomic_inverse(z, beta, u, mu)

    def fixed(s, mt, n0, coeff):
        # Replace only the atomic term, retaining the separately calculated S2, n0, a, mt.
        q = u*u*7*n0*(1-n0)
        result = coeff*s/(1-((z+mt)/q-inv/q)*s)
        return result.real+1j*np.minimum(result.imag, -1.e-6)

    stable = fixed(s2, diag["mut"], diag["n0"], diag["a"])
    at = ipt.atomic(mu, beta, u, 8)
    hole = np.dot(8-np.arange(9), at["p"])/8
    cpu_inv = ipt.a_over_sigma_atomic(z, mu, beta, u, 8, .5)*(7*u*u/4)
    ri = np.abs(cpu_inv/inv-1)
    sources = dict(model=row["model"], nu=float(row["nu"]), u=u, mu=mu, excess=mu-3.5*u,
                   hole=hole, sat=bool(hole < ipt.SAT), ratio_error=max(ri), cpu_bias=rel(sc, stable))
    for label, mixed in (("fp64", False), ("mixed", True)):
        state = resident.solve_resident(g["nu"], seed=dict(w=w, sig=sig, dm=dm, mu=mu),
                                        maxit=1, mix=1., verbose=False, mixed=mixed)
        first = state["hist"][0]
        if mu != first[1]:
            raise ArithmeticError("The first step moved mu")
        fft = resident._cache.ws.fft
        s_gpu = (fft.re.get()+1j*fft.im.get())[len(w)-1:]
        fixed_gpu = fixed(s_gpu, first[2], first[4], first[6])
        e = rel(state["sig"], sc)
        if abs(e-float(row[label+"_dsigma"])) > 1e-10:
            raise ArithmeticError("Replay drift")
        if label == "fp64":
            # Independent reference at large output errors and at the worst atomic ratio.
            offsets = np.unique([np.argmax(abs(sc-stable)), np.argmax(abs(sc-state["sig"])),
                                 np.argmax(ri), len(w)//2, 0, len(w)-1])
            if abs(beta*(mu-3.5*u)) < 100 or 0 <= mu < 3.5*u:
                reference = [direct(z[i], mu, beta, u) for i in offsets]
                sources["cpu_decimal"] = max(abs(cpu_inv[offsets]/reference-1))
                sources["stable_decimal"] = max(abs(inv[offsets]/reference-1))
            else:
                sources.update(cpu_decimal=None, stable_decimal=None)
        sources.update({label+"_raw": e, label+"_corrected": rel(fixed_gpu, stable),
                        label+"_bias": rel(state["sig"], fixed_gpu),
                        label+"_s2": rel(s_gpu, s2), label+"_mt": first[2]-diag["mut"]})
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--single", help=argparse.SUPPRESS)
    parser.add_argument("--models", nargs="+")
    a = parser.parse_args()
    table = read(a.source)
    files = {p.stem: p for p in (data_path()/"theory/ipt").glob("*.npz")}
    names = sorted({r["model"] for r in table})
    if set(names)-files.keys() or a.models and set(a.models)-files.keys():
        parser.error("Input names must match local models")
    if a.single:
        sys.path.insert(0, str(ORIGINAL))
        import dmft_ipt as cpu
        with np.load(files[a.single], allow_pickle=False) as archive:
            w, nu, s = archive["w"], np.round(archive["nu"], 1), archive["sigma"]
        lat = cpu.Lattice(*cpu.sample_BZ_direct(6), cpu.SBhamiltonian(), w, 1/(11.6*cpu.KB))
        result = []
        for row in table:
            if row["model"] == a.single:
                j, = np.flatnonzero(nu == float(row["nu"]))
                result.append(examine(w, s[j].astype(complex), row, lat))
        write_csv(a.out/"error.csv", result)
        return
    names = a.models or names
    prepare(a.out, source=digest(a.source), hashes={name: digest(files[name]) for name in names},
            beta="1/(11.6*KB)", decimal_precision=80, rng=None)
    rows = []
    for name in names:
        folder = a.out/name
        folder.mkdir()
        env = model_env(name, folder)
        env["IPT_NPROC"] = "2"
        cmd = [sys.executable, str(Path(__file__).resolve()), str(a.source.resolve()),
               str(folder.resolve()), "--single", name]
        with (folder/"driver.log").open("x") as log:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        batch = read(folder/"error.csv")
        rows.extend(batch)
        print(name, *(max(float(r[k]) for r in batch) for k in
                      ("fp64_raw", "fp64_corrected", "mixed_corrected")), flush=True)
    write_csv(a.out/"error.csv", rows)


if __name__ == "__main__":
    main()
