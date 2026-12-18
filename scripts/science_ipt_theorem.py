"""A solvable counterexample for modified SU(N) IPT, with two independent thermal traces."""
import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from cascade_science.exact_impurity import solve
from cascade_science.ipt_reference import discrete_second, interpolate
from cascade_science.two_site import auxiliary, first_lines, ground_exact, ground_ipt, finite_ipt
from science_ipt_runs import prepare
from science_ipt_weights import write_csv


def exact(n, beta, u, v):
    r = solve(n, beta, u, 0., 0., v)
    x = n*(n-1)/2*(r.pair-r.n)+n*n/8
    h = v*1.e-4
    def free(y):
        return -solve(n, beta, u, 0., 0., y).log_partition/beta
    y = (free(v+h)-free(v-h))/(2*h)
    return x, y, -r.log_partition/beta


def cold():
    for n in (2, 4, 6, 8, 10, 12):
        for t in (.5, .2, .1, .05, .02, .01, .005, .002, .001, .0005, .0002):
            u, v = 1., t
            ipt = ground_ipt(n, u, v)
            energy, x, y = ground_exact(n, u, v)
            # Exact trace over all sectors, with T small compared with the exchange splitting.
            beta = 40/t**2
            if n <= 8:
                tx, ty, f = exact(n, beta, u, v)
                error_x = abs(x-tx)
                error_y = abs(y-ty)
                error_f = abs(f-energy)
            else:
                error_x = error_y = error_f = None
            a = finite_ipt(n, beta, u, v)
            yield dict(n=n, t=t, beta=beta, x_exact=x, x_ipt=ipt.charge_energy, y_exact=y, y_ipt=ipt.mixing,
                       x_over_t2=x/t**2, ipt_over_t2=ipt.charge_energy/t**2, ratio=x/ipt.charge_energy,
                       y_over_t=y/t, ipt_y_over_t=ipt.mixing/t, exact_energy=energy, curl=ipt.curl,
                       curve_over_t=ipt.curl/t, dx_trace=error_x, dy_trace=error_y, df_trace=error_f,
                       dx_thermal=abs(a.charge_energy-ipt.charge_energy), dy_thermal=abs(a.mixing-ipt.mixing))


def finite():
    for n in (2, 8):
        for beta in (.1, .25, 1., 2., 5., 20., 200.):
            for v in (.5, 2., 6., 12.):
                u = 58.16
                x, y, _ = exact(n, beta, u, v)
                r = finite_ipt(n, beta, u, v)
                # Algebraically independent evaluation of the interpolation.
                z = 1j*np.pi/beta*(2*np.arange(12)+1)
                s2 = discrete_second(z, beta, u, [-v, v], [.5, .5], n)
                s = interpolate(z, s2, beta, u, 0., 0., .5, r.pair, .5, n)
                h = auxiliary(n, beta, u, v)
                off = np.linalg.inv(z[:, None, None]*np.eye(len(h))-h)[:, 0, 0]
                yield dict(n=n, u=u, v=v, beta=beta, x_exact=x, x_ipt=r.charge_energy,
                           y_exact=y, y_ipt=r.mixing, pair_ipt=r.pair,
                           ratio=x/r.charge_energy, sigma_error=max(abs(s-off*r.mass)))


def lines():
    for n in (2, 4, 6, 8, 10, 12):
        for t in (.02, .01, .005, .002, .001, .0005, .0002):
            (e, w), (et, wt) = first_lines(n, 1., t)
            r = solve(n, 40/t**2, 1., 0., 0., t)
            low = abs(r.poles) < .25
            ed_mass = r.weights[low].sum()
            ed_energy = (abs(r.poles[low]) @ r.weights[low])/ed_mass
            if abs(ed_mass-w) > 1.e-9 or abs(ed_energy-e) > 1.e-9:
                raise ArithmeticError("Reduced spectrum disagrees with thermal Lehmann sum")
            yield dict(n=n, t=t, low_energy=e, low_weight=w, ipt_energy=et, ipt_weight=wt,
                       exact_gap_coeff=e/t**2, ipt_gap_coeff=et/t**2, exact_weight_coeff=w/t**2,
                       ipt_weight_coeff=wt/t**2, de_full=e-ed_energy, dw_full=w-ed_mass)


def prescription(method, n, beta, u, v):
    if method == "exact":
        if beta:
            return exact(n, beta, u, v)[:2]
        return ground_exact(n, u, v)[1:]
    ipt = finite_ipt(n, beta, u, v) if beta else ground_ipt(n, u, v)
    return ipt.charge_energy, ipt.mixing


def loops():
    # Counterclockwise integration of dF = X dU + Y dv, units meV.
    a, b, c, d = 50., 60., 1., 3.
    for n, beta in ((2, 0.), (8, 0.), (8, 1.)):
        for method in ("exact", "ipt"):
            def values(u, v):
                return prescription(method, n, beta, u, v)
            for k in (8, 16):
                t, weight = np.polynomial.legendre.leggauss(k)
                u = (t+1)*(b-a)/2+a
                v = (t+1)*(d-c)/2+c
                ux = (b-a)/2 * (weight @ [values(x, c)[0]-values(x, d)[0] for x in u])
                vy = (d-c)/2 * (weight @ [values(b, y)[1]-values(a, y)[1] for y in v])
                by_curl = None
                if method == "ipt" and not beta:
                    by_curl = quad(lambda w: quad(lambda z: -ground_ipt(n, w, z).curl,
                                                  c, d)[0], a, b)[0]
                yield dict(n=n, beta=beta or "inf", method=method, points=k, xdu=ux, ydv=vy,
                           integral=ux+vy, minus_curl=by_curl)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    prepare(a.out, bath_energy=0., mu_f=0., loop=[[50., 60.], [1., 3.]], rng=None)
    for name, gen in (("cold", cold), ("lines", lines), ("finite", finite), ("loops", loops)):
        rows = list(gen())
        write_csv(a.out/(name+".csv"), rows)
        for row in rows:
            if (name == "cold" and row["t"] == .0002 or
                    name == "finite" and row["n"] == 8 and row["v"] == 2. and row["beta"] in (1., 20., 200.) or
                    name == "loops" and row["points"] == 16):
                print(name, row, flush=True)


if __name__ == "__main__":
    main()
