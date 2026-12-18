"""Finite bandwidth on the exchange scale. Full vs projected SU(N) and IPT."""
import argparse
from pathlib import Path

import numpy as np

from cascade_science.exchange_bath import ipt, memory, predict, predict_lanczos, remainder
from cascade_science.three_site import solve
from science_ipt_runs import prepare
from science_ipt_weights import write_csv


def evaluate(n, xi, width, ts, inner, outer):
    eff = solve(n, xi, width)
    slope = np.hypot(6., width)
    correction = 18*np.tanh(.5*xi*slope)/slope
    w = eff.weights.sum()
    f, b, c = eff.modes
    exact_limit = eff.green(inner)
    kernel = remainder(eff, inner)
    alt_limit = 1/(inner/36-inner/(inner**2-width**2))
    label = dict(n=n, xi=xi, width=width)
    rule = dict(**label, k=eff.x, w=w, h=eff.h, ipt_x=5+correction,
                ipt_y=-2*n*(1+correction), ipt_g_error=max(abs(exact_limit-alt_limit)),
                sum_rule=w-4*(1+eff.x), overlap=max(abs(f @ b), abs(f @ c)),
                eom=np.linalg.norm(eff.poles*b-width*c-f), second=np.linalg.norm(eff.poles*c-width*b),
                memory_mass=(eff.weights @ eff.poles**2)/w**2-1,
                max_imag=kernel.imag.max(), subspace=eff.dimension, largest_low=eff.largest_block)
    rows, compressed = [], []
    if xi == .1:
        for length in (24, 48, 96, 192):
            mem = memory(eff, length)
            p = predict_lanczos(mem, ts[-1])
            compressed.append(dict(**label, steps=length, nodes=len(mem.poles),
                                   diff=max(abs(mem.evaluate(inner)-kernel)),
                                   last_norm=mem.last_norm, x2=p.x/ts[-1]**2, y1=p.y/ts[-1],
                                   inner=max(abs(p.green(inner*ts[-1]**2)-exact_limit))))
    for t in ts:
        r = t*t
        full = solve(n, xi, width, t)
        rule.update(dimension=full.dimension, largest_block=full.largest_block)
        x, y = full.x, full.y
        wi = full.weights[abs(full.poles) < .2].sum()/r
        h = full.weights[abs(abs(full.poles)-2.) < .5].sum()/r
        actual_in, actual_out = full.green(inner*r), full.green(outer)
        ip = ipt(n, xi, width, t)
        p = predict(eff, t)
        finer = predict(eff, t, order=24, levels=84)
        moments = .25+2*(n-2)*x/n
        f0 = ip.weights[abs(ip.energy) < .2].sum()/r
        rows.append(dict(**label, t=t, x=x/r, y=y/t, w=wi, h=h, dx=x/r-eff.x, dy=y/t-eff.y,
                         dw=wi-w, dh=h-eff.h, moment=full.weights @ full.poles**2-r-moments,
                         norm=full.weights.sum()-1, mean=full.weights @ full.poles,
                         inner=max(abs(actual_in-exact_limit)), ipt_inner=max(abs(ip.green(inner*r)-actual_in)),
                         ipt_outer=max(abs(ip.green(outer)-actual_out)), ipt_dx=abs(ip.x-x), ipt_dy=abs(ip.y-y),
                         ipt_x=ip.x/r, ipt_y=ip.y/t, ipt_w=f0,
                         ipt_asymptotic=max(abs(ip.green(inner*r)-alt_limit)),
                         corrected_x=p.x/r, corrected_y=p.y/t, corrected_dx=abs(p.x-x), corrected_dy=abs(p.y-y),
                         corrected_inner=max(abs(p.green(inner*r)-actual_in)),
                         corrected_outer=max(abs(p.green(outer)-actual_out)),
                         dx_grid=p.x-finer.x, dy_grid=(p.y-finer.y)/t,
                         mass_grid=p.mass-finer.mass, tail=p.cutoff_bound))
    return rule, rows, compressed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    ns = (2, 4, 6, 8)
    xis = (.02, .1, .3)
    widths = (0., 2., 8., 24.)
    ts = (.005, .0025, .00125, .000625)
    inner, outer = 1j*np.geomspace(.5, 40, 14), 1j*np.geomspace(.15, 4, 12)
    prepare(a.out, n=ns, xi=xis, widths=widths, ts=ts, u=1., inner=inner.imag.tolist(),
            outer=outer.imag.tolist(), steps=[24, 48, 96, 192], quadrature=[[16, 76], [24, 84]], seed=None)
    rules, cases, trials, orders = [], [], [], []
    for n in ns:
        for xi in xis:
            for width in widths:
                rule, rows, compressed = evaluate(n, xi, width, ts, inner, outer)
                rules.append(rule)
                cases.extend(rows)
                trials.extend(compressed)
                for method in ("ipt", "corrected"):
                    slope = dict(n=n, xi=xi, width=width, method=method)
                    for key in ("inner", "outer", "dx", "dy"):
                        err = [r[method+"_"+key] for r in rows[-3:]]
                        slope[key] = np.polyfit(np.log(ts[-3:]), np.log(err), 1)[0] if min(err) > 0 else None
                    orders.append(slope)
                print(n, xi, width, *(round(rule[k], 6) for k in ("k", "ipt_x", "w")),
                      *(round(slope[k], 4) for k in ("inner", "outer", "dx", "dy")), flush=True)
    for name, table in [("limits", rules), ("cases", cases), ("lanczos", trials), ("orders", orders)]:
        write_csv(a.out/(name+".csv"), table)
    for table, keys in ((rules, ("sum_rule", "overlap", "eom", "second")),
                        (cases, ("norm", "mean", "moment", "dx_grid", "dy_grid", "mass_grid", "tail"))):
        print({key: max(abs(r[key]) for r in table) for key in keys})


if __name__ == "__main__":
    main()
