"""Strong-coupling expansion and attempt to falsify the two-pair correction."""
import argparse
from pathlib import Path

import numpy as np

from cascade_science.exact_impurity import solve
from cascade_science.satellite import exact, prediction
from science_ipt_runs import prepare
from science_ipt_weights import write_csv


def mixed(n, t, solver):
    # U=1. Fourth-order derivative in t, entirely external to the estimator.
    step = t*.001
    points = [solver(n, t+i*step) for i in (-2, -1, 1, 2)]
    x, y = np.array([(q.x, q.y) for q in points]).T
    return np.array([1., -8., 8., -1.]) @ (x+t*y)/(12*step)


def run():
    z = 1j*np.geomspace(.15, 4, 45)
    for n in (2, 4, 6, 8, 10, 12):
        for t in (.04, .03, .02, .01, .005, .0025, .00125, .000625, .0003125):
            ref = exact(n, t)
            sphere = abs(ref.e-2.) < .5
            main = abs(ref.e-.5) < .28
            if n <= 8:
                thermal = solve(n, 40/t**2, 1., 0., 0., t)
                if (max(abs(thermal.green(z)-ref.green(z))) > 1e-9 or
                        abs(thermal.weights[abs(abs(thermal.poles)-2.) < .5].sum()-ref.w[sphere].sum()) > 1e-9):
                    raise ArithmeticError("Disagreement with complete Lehmann sum")
            for method in ("exact", "stock", "shift", "satellite"):
                def calc(n, ratio):
                    return exact(n, ratio) if method == "exact" else prediction(n, ratio, method)
                r = ref if method == "exact" else calc(n, t)
                sat = abs(r.e-2.) < .5
                if t <= .005 and n >= 4 and (sum(main) != 2 or sum(sphere) < 1):
                    raise ArithmeticError("Unexpected atomic multiplets")
                yield dict(n=n, t=t, method=method, x2=r.x/t**2, y1=r.y/t,
                           e2=r.e[0]/t**2, w2=r.w[0]/t**2, h2=r.w[sat].sum()/t**2,
                           moment=r.c, curl=mixed(n, t, calc), dx=abs(r.x-ref.x),
                           dy=abs(r.y-ref.y), de=abs(r.e[0]-ref.e[0]), dw=abs(r.w[0]-ref.w[0]),
                           diff_max=max(abs(r.green(z)-ref.green(z))),
                           split=(np.ptp(ref.e[main])/t**2 if sum(main) >= 2 else None),
                           **r.balance(n, t))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    prepare(a.out, beta="infinite", u=1., bath=0., z=[.15, 4., 45], n=[2, 4, 6, 8, 10, 12], rng=None)
    rows = list(run())
    write_csv(a.out/"series.csv", rows)
    orders = []
    for n in (4, 6, 8, 10, 12):
        for method in ("stock", "shift", "satellite"):
            data = [r for r in rows if r["method"] == method and r["n"] == n and .00125 <= r["t"] <= .005]
            x = np.log([r["t"] for r in data])
            record = dict(n=n, method=method)
            for k in ("dx", "dy", "de", "dw", "diff_max", "curl"):
                y = np.abs([r[k] for r in data])
                record[k] = (np.polyfit(x, np.log(y), 1)[0] if min(y) > 0 else None)
            orders.append(record)
            if n == 8:
                print(method, [round(float(r), 3) for r in list(record.values())[2:]])
    write_csv(a.out/"orders.csv", orders)
    for r in rows:
        if r["n"] == 8 and r["t"] in (.0003125, .01, .04):
            print(r["t"], r["method"], *(round(r[k], 7) for k in ("x2", "y1", "e2", "w2", "h2", "diff_max")))
    print("maximum error", *(max(abs(r[k]) for r in rows)
          for k in ("norm", "second", "hybrid", "equal", "centered")))


if __name__ == "__main__":
    main()
