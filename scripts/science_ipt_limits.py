"""Abolish lattice and FFT errors at a small impurity. Also audit algebraic and code limits."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys
import warnings

import numpy as np

from cascade_science.exact_impurity import solve
from cascade_science.ipt_reference import (Matsubara, atomic_inverse, interpolate, moment,
                                             pair_min, two_level)
from cascade_science.thf_reference import Lattice, Model, hamiltonian, rai_matrices
from science_ipt_axis import verified
from science_ipt_runs import ORIGINAL, prepare, json_dump
from science_ipt_weights import write_csv


def specimen(u, mu, bath, v, beta=1.):
    r = solve(8, beta, u, mu, bath, v)
    z = 1j*np.pi/beta*(1+2*np.arange(16))
    mt, s2 = two_level(z, beta, u, bath, v, r.n)
    ipt = interpolate(z, s2, beta, u, mu, mt, r.n, r.pair, r.n)
    exact = r.sigma(z)
    x = 7*u*(r.n-.5)
    g = 1/(z+mu-x-v**2/(z-bath)-ipt)
    error = abs(ipt-exact)
    return dict(u=u, mu=mu, bath=bath, hybrid=v, beta=beta, n=r.n, pair=r.pair,
                margin=r.pair-pair_min(r.n), exact_re=exact[0].real, exact_im=exact[0].imag,
                ipt_re=ipt[0].real, ipt_im=ipt[0].imag, diff=error[0],
                rel=error[0]/abs(exact[0]) if u else None, gf_err=abs(g[0]-r.green(z[0])),
                max_err=error.max(), max_im=ipt.imag.max(),
                eom_moment=moment(r.n, r.pair, u),
                norm_err=abs(r.weights.sum()-1))


def gauge():
    # Shift every one-body energy and the chemical potential together.
    # bath is relative, and hence unchanged. Auxiliary mt is relative as well.
    import ipt
    u, beta, mu, v, e = 58.16, 1., 78., 2., 0.
    r = solve(8, beta, u, mu, e, v)
    w = np.array([0.])
    z = w+1j*np.pi/beta
    mt, s2 = two_level(z, beta, u, e, v, r.n)
    a = ipt.a_coeff(r.n, r.pair, r.n, 8)
    base = interpolate(z, s2, beta, u, mu, mt, r.n, r.pair, r.n)
    m = Model()
    lat = Lattice.build(m, 6, False)
    trace = lat.direct(z+mu-base, z+mu)
    rows = []
    for shift in [-90., -25., 0., 1., 5., 10., 20., 50., 100., 170.]:
        shifted = lat.direct(z+mu+shift-base-shift, z+mu+shift-shift)
        b = ipt.b_func(w, mu+shift, mt+shift, r.n, beta, u, 8, z[0].imag)
        stock = a*s2/(1-b*s2)
        test = interpolate(z, s2, beta, u, mu+shift, mt+shift, r.n, r.pair, r.n)
        local = interpolate(z, s2, beta, u, mu+shift-shift, mt+shift-shift, r.n, r.pair, r.n)
        rows.append(dict(shift=shift, lattice=abs(trace-shifted).max(), atom=abs(test-base)[0],
                         code=abs(stock-base)[0], difference=abs(stock-test)[0], relative=abs(local-base)[0]))
    return rows


def continuum():
    mesh_rows = []
    for beta, mu, v, e in [(1., 78., 2., 0.), (1., 3., 13., -12.), (.1, 78., 2., 0.)]:
        u = 58.16
        r = solve(8, beta, u, mu, e, v)
        for size in (64, 128, 256, 512, 1024, 2048):
            grid = Matsubara(beta, size)
            z = grid.z
            mt, exact = two_level(z, beta, u, e, v, r.n)
            g0 = 1/(z+mt-v**2/(z-e))
            s2 = grid.sigma2(g0, mt, v**2, u)
            g = r.green(z)
            s = z+mu-7*u*(r.n-.5)-v**2/(z-e)-1/g
            pair = r.n**2+grid.trace(s*g)/(7*u)
            mesh_rows.append(dict(beta=beta, mu=mu, hybrid=v, bath=e, size=size,
                                  s2_max=abs(s2-exact).max(), s2_first=abs(s2[0]-exact[0]),
                                  n_err=abs(grid.occ(g)-r.n), d_err=abs(pair-r.pair),
                                  n0_err=abs(grid.occ(g0)-r.n)))
    return mesh_rows


def lattice(archive):
    h, wk = rai_matrices(archive)
    p = Model()
    real = h[:len(h)//2]
    z = np.array([np.pi*1j, 12.3+1j, -.82+.05j, 3e-3j, 1e-5j])
    unreduced = Lattice(h, wk, reduce=False)
    reduced = Lattice(h, wk)
    f, c = z-2, z+3
    projected = reduced.green(f, c)
    dense = unreduced.direct(f, c)
    return dict(error_plus=float(abs(real-hamiltonian(p, real[:, 2, 4]/p.velocity)).max()),
                count=len(real), reduced=len(reduced.h), norm=float(wk.sum()),
                weights=[float(x) for x in np.unique(wk*24300)],
                z_im=z.imag.tolist(), errors=abs(dense-projected).max(axis=0).tolist())


def saturation():
    import ipt
    z = np.linspace(-300, 300, 101)+.25j
    rows = []
    for mu in [-450., -250., -215., -200., -170., 0., 120., 205., 215., 222., 224., 225., 250., 450.]:
        n0, u, beta = .6, 58.16, 1.
        ref = atomic_inverse(z, beta, u, mu)
        val = ipt.a_over_sigma_atomic(z, mu, beta, u, 8, n0)*7*u*u*n0*(1-n0)
        rows.append(dict(mu=mu, max_error=abs(val-ref).max(),
                         relative=float(np.linalg.norm(val-ref)/np.linalg.norm(ref))))
    return rows


def zero_interaction(cpu_only):
    import dmft_ipt
    if dmft_ipt.U != 0:
        raise ValueError("Set IPT_U=0 prior to import")
    paths = {"cpu": dmft_ipt.solve}
    if not cpu_only:
        import ipt_gpu
        paths.update(fp64=ipt_gpu.solve_gpu, hybrid=ipt_gpu.solve_hybrid,
                     mixed=partial(ipt_gpu.solve_resident, mixed=True), accelerated=ipt_gpu.solve_accelerated)
    results = {}
    for label, solver in paths.items():
        with warnings.catch_warnings(record=True) as notes:
            try:
                r = solver(0., maxit=8, verbose=False)
                results[label] = dict(success=bool(r["converged"]), max_abs=float(abs(r["sig"]).max()))
            except (ArithmeticError, ValueError, RuntimeError) as e:
                results[label] = dict(success=False, error=f"{type(e).__name__}: {e}")
        results[label]["warnings"] = [str(x.message) for x in notes[:5]]
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    ap.add_argument("--cpu-only", action="store_true")
    a = ap.parse_args()
    prepare(a.out, grid="exact finite impurity", rng=None, cpu_only=a.cpu_only, IPT_U_for_code_limit=0)
    for key in list(os.environ):
        if key.startswith("IPT_"):
            del os.environ[key]
    os.environ.update(IPT_U="0", IPT_TERMS="lmf", IPT_NPROC="4")
    sys.path.insert(0, str(ORIGINAL))
    rows = [specimen(58.16, mu, e, v) for mu in (0., 30., 53., 78., 90., 124., 153.)
            for e in (0., -8., 8.) for v in (0., 1., 2., 4., 10., 20.)]
    weak = [specimen(u, 2.5, -.7, 2., .3) for u in (0., .01, .02, .04, .08, .16, .32, .64, 1.28)]
    write_csv(a.out / "finite.csv", rows)
    write_csv(a.out / "weak.csv", weak)
    write_csv(a.out / "gauge.csv", gauge())
    write_csv(a.out / "moments.csv", continuum())
    write_csv(a.out / "saturation.csv", saturation())
    json_dump(a.out / "lattice.json", lattice(verified(a.qmc, "w2dynamics_input_files.zip")))
    json_dump(a.out / "zero.json", zero_interaction(a.cpu_only))


if __name__ == "__main__":
    main()
