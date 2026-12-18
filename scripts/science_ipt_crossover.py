"""Two-scale convergence and independent tests of the exchange spectral formula."""
import argparse
from pathlib import Path

import numpy as np

from cascade_science.exact_impurity import solve
from cascade_science.exchange_spectrum import coefficients, predict
from cascade_science.two_site import auxiliary, finite_ipt
from science_ipt_runs import prepare
from science_ipt_weights import write_csv


def reference_ipt(n, beta, t):
    q = finite_ipt(n, beta, 1., t)
    aux = auxiliary(n, beta, 1., t)
    h = np.zeros((len(aux)+2, len(aux)+2))
    h[0, 1] = h[1, 0] = t
    h[0, 2] = h[2, 0] = np.sqrt(q.mass)
    h[2:, 2:] = aux
    e, v = np.linalg.eigh(h)
    return e, v[0]**2, q.charge_energy, q.mixing


def loss(e, w, z, expected):
    return max(abs((1/(z[:, None]-e)) @ w-expected))


def benchmark(n, xi, t, outer, inner):
    r = t*t
    s = coefficients(n, xi)
    a = np.sqrt(s.k+1)
    ed = solve(n, xi/r, 1., 0., 0., t)
    inside, outside = ed.green(r*inner), ed.green(outer)
    lines, data = [], []
    e, w = abs(ed.poles), ed.weights
    idx = np.argmin(abs(e[:, None]/r-s.c), axis=1)
    for i, c in enumerate(s.c):
        mask = (idx == i) & (e < .2)
        obs = w[mask].sum()/r
        center = w[mask] @ e[mask]/(r*r*obs) if obs else None
        lines.append(dict(n=n, xi=xi, t=t, c=c, rho=s.rho[i], predicted=s.w[i],
                          observed=obs, error=obs-s.w[i], center=center))
    info = dict(n=n, xi=xi, t=t, k=s.k, a=a, h=s.h, W=s.w.sum(), b=s.b.sum(),
                norm=s.rho.sum()-1, second=s.w.sum()-4*(1+s.k),
                trace=s.rho @ (s.c/2*np.tanh(s.c*xi/2))-s.k/n+1,
                jensen=a*np.tanh(a*xi)-s.k/n+1, inner_limit=max(abs(inside-s.inner(inner))),
                total_weight_error=sum(abs(q["error"]) for q in lines),
                satellite_error=w[abs(e-2) < .5].sum()/r-s.h)
    for method in ("exact", "ipt", "cold", "compressed", "resolved"):
        balance = None
        if method == "exact":
            pos, mass, x, y = ed.poles, ed.weights, ed.charge_energy, ed.mixing
        elif method == "ipt":
            pos, mass, x, y = reference_ipt(n, xi/r, t)
        else:
            spec = predict(n, xi, t, method)
            pos, mass = np.r_[-spec.e, spec.e], np.tile(spec.w/2, 2)
            x, y = spec.x, spec.y
            balance = max(map(abs, spec.balance().values()))
        data.append(dict(n=n, xi=xi, t=t, method=method, x2=x/r, y1=y/t,
                         h2=mass[abs(abs(pos)-2) < .5].sum()/r, W=mass[abs(pos) < .2].sum()/r,
                         dx=abs(x-ed.charge_energy), dy=abs(y-ed.mixing), balance=balance,
                         outer=loss(pos, mass, outer, outside) if method != "exact" else 0.,
                         inner=loss(pos, mass, r*inner, inside) if method != "exact" else 0.))
    return lines, data, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    ns, xis = (2, 4, 6, 8), (.01, .05, .1, .15, .2, .5, 1.)
    ts = (.02, .01, .005, .0025, .00125, .000625, .0003125, .00015625)
    outer = np.geomspace(.15, 4, 45)*1j
    inner = np.r_[np.geomspace(.5, 40, 45)*1j, np.arange(0, 22, .25)+1j]
    prepare(a.out, n=ns, xi=xis, t=ts, u=1., inner=[str(x) for x in inner], outer=outer.imag.tolist(),
            bath=0., mu=0., seed=None)
    series, lines, checks, orders = [], [], [], []
    for n in ns:
        for xi in xis:
            for t in ts:
                part, rows, info = benchmark(n, xi, t, outer, inner)
                series.extend(rows)
                lines.extend(part)
                checks.append(info)
            for method in ("ipt", "cold", "compressed", "resolved"):
                group = [r for r in series if (r["n"], r["xi"], r["method"]) == (n, xi, method)
                         and .0003125 <= r["t"] <= .00125]
                slopes = dict(n=n, xi=xi, method=method)
                for k in ("dx", "dy", "inner", "outer"):
                    x, y = np.array([(r["t"], r[k]) for r in group]).T
                    slopes[k] = np.polyfit(np.log(x), np.log(y), 1)[0] if min(y) > 0 else None
                orders.append(slopes)
    for name, rows in [("lines", lines), ("series", series), ("checks", checks), ("orders", orders)]:
        write_csv(a.out/(name+".csv"), rows)
    print("sum, W, trace", *(max(abs(r[k]) for r in checks) for k in ("norm", "second", "trace")))
    print("max equal-time errors", max(abs(q["balance"]) for q in series if q["balance"] is not None))
    for r in orders:
        if r["n"] == 8 and r["xi"] == .1:
            print(r["method"], *(round(r[k], 5) for k in ("dx", "dy", "inner", "outer")))
    for r in series:
        if r["n"] == 8 and r["xi"] == .1 and r["t"] in (.01, .00125):
            print(r["method"], *(float(r[k]) for k in ("t", "x2", "y1", "W", "h2", "inner", "outer")))


if __name__ == "__main__":
    main()
