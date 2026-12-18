"""Find a charge-facet crossing with eta only in b. Independently of the contour solver."""
import argparse
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from cascade_science.atomic_chain import Chain
from cascade_science.bath import hybridization
from cascade_science.ipt_reference import moment, pair_min
from cascade_science.radial import Hexagon
from cascade_science.spline_integral import SplineGrid
from cascade_science.thf_reference import Lattice, Model, Problem, State, crossing
from science_ipt_axis import configuration
from science_ipt_control import proposal
from science_ipt_line_axis import seeds, transport
from science_ipt_nested import BETA
from science_ipt_runs import CONTROL, json_dump, prepare
from science_ipt_weights import write_csv

NU = 1.8
POSITIONS = ("lo", "root", "hi")


class AtomicAxis(Problem):
    """Use exact thermal weights, tighter scalar solves and the atomic Jacobi continued fraction."""
    def __init__(self, p, lattice, beta, size, eta=0.):
        super().__init__(p, lattice, beta, size)
        self.grid = SplineGrid(beta, size)
        self.eta = eta

    def step(self, nu, state):
        p, grid, s = self.model, self.grid, state.sigma
        u, z, vf = p.u, grid.z, state.vf
        vc = nu-vf
        shift, hc = p.w*vc, p.w*vf+p.v*vc
        hf = hc-shift-7*u*vf/8
        f, c = z+hf-s, z+1j*self.broadening
        cache = {}

        def charge(x):
            if x not in cache:
                cache[x] = self.lattice.green(f+x, c+x)
            gf, gc = cache[x]
            return 8*grid.trace(gf)+16*grid.trace(gc)-nu

        mc = crossing(charge, state.mu_c, tol=2.e-13)
        gf, gc = cache[mc]
        n = grid.occ(gf)
        bare = 1/gf+s-hf-mc
        mt = crossing(lambda x: grid.occ(1/(bare+x))-n, state.mt, tol=2.e-13)
        g0 = 1/(bare+mt)
        n0 = grid.occ(g0)
        mu = mc+hc
        pair = n**2+grid.trace(s*gf)/(7*u)
        m = moment(n, pair, u)
        if not 0 < n0 < 1 or m <= 0:
            raise ArithmeticError("Nonphysical normalization")
        chain = Chain.build(grid.beta, u, mu)
        s2 = grid.sigma2(g0, mt, self.lattice.variance, u)
        sigma = m/(7*u*u*n0*(1-n0)/s2+chain.correction(z, mt+shift, self.eta))
        raw = State(8*n-4, mc, mt, sigma)
        r = dict(eta=self.eta, nf=n, pair=pair, margin=float(pair-pair_min(n)), moment=m,
                 mu=mu, mu_c=mc, mt=mt, mu_f=mu-shift, b2=chain.bath_mass,
                 dvf=abs(raw.vf-vf), ds=float(max(abs(sigma-s))), charge_error=abs(charge(mc)),
                 n0_error=abs(n-n0), max_imag=float(max(s.imag)), sigma_re=s[0].real, sigma_im=s[0].imag)
        if not np.isfinite(list(r.values())).all():
            raise ArithmeticError("Numerical overflow")
        return raw, r


def study(q, seed, mass):
    # The contour calculation is deliberately absent from both seeds and acceptance.
    seed = transport(seed, BETA, mass, q)
    cache = {}
    rows = []

    def run(eta):
        eta = float(eta)
        if eta not in cache:
            q.eta = eta
            st = cache[min(cache, key=lambda v: abs(v-eta))][0] if cache else seed
            st, info, _ = q.solve(NU, st, mix=.22, maxit=400, tol=8.e-11, depth=7)
            _, r = q.step(NU, st)
            if (not info["converged"] or max(40*r["dvf"], r["ds"]) > 8.e-11 or r["max_imag"] >= 0
                    or max(r["n0_error"], r["charge_error"]) > 1.e-12):
                raise ArithmeticError(f"Unresolved root at {eta} with {r}")
            cache[eta] = st, r
            rows.append(dict(calls=info["iterations"], **r))
        return cache[eta][1]["margin"]

    root = brentq(run, 0., .25, xtol=1.e-10)
    if not 0 < root < .25 or abs(run(root)) > 1.e-12:
        raise ArithmeticError("No interior facet crossing")
    return rows, [cache[t] for t in (0., root, .25)]


def rational(q, grid, out, tag, st, r):
    p, z = q.model, q.grid.z
    h = r["mu_f"]-7*p.u*st.vf/8
    d = hybridization(q.lattice, z, r["mu_c"], 1., h, st.sigma)[0]
    sd, ds = proposal(z[:1536], d[:1536], q.lattice.variance, 250., .5)
    ss, ssdiag = proposal(z[:1536], st.sigma[:1536], r["moment"], 350., .2)
    case = dict(grid=grid, damping="1", nu="1.8", beta=str(Q(float(BETA))), u="58.16",
                vf=str(float(st.vf)), mu_c=str(r["mu_c"]), m=str(r["mt"]), strength=str(r["moment"]),
                eta=str(r["eta"]), constraint=tag, bath=sd, self_energy=ss)
    json_dump(out/f"L{grid}_{tag}.json", case)
    json_dump(out/f"L{grid}_{tag}_fit.json", dict(bath=ds, self_energy=ssdiag))
    print(grid, tag, ds, ssdiag, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--grids", type=int, nargs="+", default=[6, 12, 0], choices=[6, 12, 0])
    ap.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    a = ap.parse_args()
    if (len(set(a.grids)) != len(a.grids) or a.sizes != sorted(set(a.sizes))
            or not set(a.sizes) <= {512, 1024, 2048, 4096, 8192, 16384}):
        ap.error("Invalid quadratures")
    p, _, hashes = configuration(CONTROL, 6, a.root/"qmc")
    if p != Model(58.16, 47.955, 49.25344797926163, 1.06, -26.184, 2.528, -4335., 1633., .339):
        raise ValueError("Unexpected model")
    initial, paths = seeds(a.root, CONTROL, p, False)
    (st, mass), = [(s, m) for nu, j, s, m in initial if nu == NU and j == 0]
    prepare(a.out, nu=NU, beta=BETA, grids=a.grids, sizes=a.sizes, broadening=1.,
            eta=[0., .25], seed=None, inputs={**hashes, **paths})
    for l in a.grids:
        lattice = Lattice.build(p, l) if l else Hexagon(p, 320)
        trials, selected = [], []
        for size in a.sizes:
            q = AtomicAxis(p, lattice, BETA, size)
            steps, states = study(q, st, mass)
            trials.extend(dict(size=size, **r) for r in steps)
            for tag, (sol, r) in zip(POSITIONS, states, strict=True):
                selected.append(dict(size=size, tag=tag, **r))
                print(l, size, tag, r["eta"], r["margin"], r["ds"], r["mu"], flush=True)
        write_csv(a.out/f"L{l}_steps.csv", trials)
        write_csv(a.out/f"L{l}_selected.csv", selected)
        for tag, (sol, r) in zip(POSITIONS, states, strict=True):
            rational(q, l, a.out, tag, sol, r)


if __name__ == "__main__":
    main()
