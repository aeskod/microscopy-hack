"""Double scaling at beta*v^2/U constant. Exact low-manifold trace vs full ED and thermal IPT."""
import argparse
from pathlib import Path

import numpy as np

from cascade_science.two_site import exchange, exchange_multiplets, finite_ipt
from cascade_science.exact_impurity import solve
from science_ipt_runs import prepare
from science_ipt_theorem import exact
from science_ipt_weights import write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    prepare(a.out, beta="xi/t**2", u=1., bath=0., t=[.0002, .0001, .00005], rng=None)
    curve, checks, levels = [], [], []
    for n in (2, 4, 6, 8):
        levels.extend(dict(n=n, kappa=k, copies=v) for k, v in sorted(exchange_multiplets(n).items()))
        for xi in np.r_[0., np.geomspace(.0001, 5., 180)]:
            (x, y), (a0, b0) = exchange(n, xi)
            curve.append(dict(n=n, xi=xi, x=x, y=y, x_ipt=a0, y_ipt=b0, ratio=x/a0))
        for xi in (.005, .01, .025, .05, .1, .2, .5, 1., 2.):
            (x, y), (a0, b0) = exchange(n, xi)
            for t in (.0002, .0001, .00005):
                beta = xi/t**2
                full = solve(n, beta, 1., 0., 0., t)
                q, j = full.charge_energy, full.mixing
                via_d, via_diff, _ = exact(n, beta, 1., t)
                ipt = finite_ipt(n, beta, 1., t)
                checks.append(dict(n=n, xi=xi, t=t, beta=beta, x=x, y=y, a=a0, b=b0,
                                   x_ed=q/t**2, y_ed=j/t,
                                   x_ipt=ipt.charge_energy/t**2, y_ipt=ipt.mixing/t,
                                   dx=q/t**2-x, dy=j/t-y, da=ipt.charge_energy/t**2-a0,
                                   db=ipt.mixing/t-b0, dx_via_d=(via_d-q)/t**2,
                                   dy_via_diff=(via_diff-j)/t))
    write_csv(a.out/"levels.csv", levels)
    write_csv(a.out/"curves.csv", curve)
    write_csv(a.out/"checks.csv", checks)
    for t in (.0002, .0001, .00005):
        print(t, [max(abs(r[k]) for r in checks if r["t"] == t) for k in ("dx", "dy", "da", "db")])
    for r in checks:
        if r["n"] == 8 and r["t"] == .00005:
            print(*[round(r[k], 6) for k in ("xi", "x", "x_ed", "a", "x_ipt", "y", "b")])


if __name__ == "__main__":
    main()
