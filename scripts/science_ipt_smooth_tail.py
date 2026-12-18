"""Continuum ultraviolet tests of the normalized IPT spectrum by unrelated quadratures."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cascade_science.atomic_chain import Chain
from cascade_science.smooth_tail import Bath, DoubleIntegral, corrected
from science_ipt_runs import prepare
from science_ipt_weights import write_csv


# One set of both signs, a particle-hole control, a broad, offset level, and N=2.
CASES = [(.55, 1.36, 8, .65), (-.55, -1.36, 8, .65), (0., 0., 8, .65),
         (.55, 1.36, 2, .65), (.55, 1.36, 8, 1.3)]
WINDOWS = [(256, .125), (512, .0625), (2048, .0625), (2048, .03125), (4096, .0625)]
ORDERS = [10, 16, 24, 32]
HEIGHTS = [32, 128, 512, 2048, 2**14, 2**18, 2**22, 2**26]


def goals(bath, atom, eta, n):
    h = bath.strength*bath.gamma
    a, b = [h*(1+1/r)+eta*atom.bath_mass for r in (n, 1-n)]
    return dict(plus_goal=a, minus_goal=b, mean_goal=(a+b)/2, difference_goal=a-b)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    prepare(a.out, cases=CASES, base=asdict(Bath()), windows=WINDOWS, orders=ORDERS,
            heights=HEIGHTS, etas=[0., .25], seed=None, units="U", normalization="S/(C U^2)")
    grids, axes = [], []
    for i, (m, mu, flavors, gamma) in enumerate(CASES):
        bath = Bath(m=m, gamma=gamma)
        atom = Chain.build(bath.beta, 1., mu, flavors)
        params = dict(case=i, m=m, mu=mu, flavors=flavors, gamma=gamma, b2=atom.bath_mass)
        for width, step in WINDOWS if i == 0 else WINDOWS[-1:]:
            v = bath.sample(width, step)
            for eta in (0., .25):
                expected = goals(bath, atom, eta, v.n)
                for radius in [32, 64, 128, 256, 512, 1024, 2048]:
                    if radius <= width/2:
                        values = v.observe(atom, eta, radius)
                        grids.append(dict(**params, width=width, step=step, n=v.n, mass=v.base_mass,
                                          triple=v.triple_mass, eta=eta, radius=radius, **expected, **values))
            print("grid", i, width, step, v.n, v.base_mass, flush=True)
        for order in ORDERS if i == 0 else ORDERS[1:3]:
            q = DoubleIntegral(bath, order)
            z = 1.37+.4j
            direct = (q.transform(z)-1/z-q.a/z**2-q.b/z**3)*z**4
            delta = abs(q.transform(z, residual=True)-direct)
            for y in HEIGHTS:
                t, s = (q.transform(1j*f, residual=True) for f in (y, 2*y))
                for eta in (0., .25):
                    expected = goals(bath, atom, eta, q.n)
                    x = corrected(y, q.a, q.b, t, bath.m, atom, eta)
                    u = corrected(2*y, q.a, q.b, s, bath.m, atom, eta)
                    diff = np.pi*(u-x).real/np.log(2)
                    axes.append(dict(**params, order=order, y=y, eta=eta, n=q.n, mass=q.mass, a=q.a,
                                     b=q.b, check=delta, mean=-x.imag, difference=diff, **expected))
            print("axis", i, order, q.n, q.mass, delta, -x.imag, diff, flush=True)
    for tag, table in [("grid", grids), ("axis", axes)]:
        if any(not np.isfinite(list(row.values())).all() for row in table):
            raise ArithmeticError("Invalid tail table")
        write_csv(a.out/(tag+".csv"), table)
    print(len(grids), len(axes), flush=True)


if __name__ == "__main__":
    main()
