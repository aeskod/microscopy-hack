"""A one-sided spectral test from the published rows alone, including sensitivity."""
import argparse
import json
from pathlib import Path

import numpy as np

from cascade_science.spectral_bounds import bin_kernel, collision_integral, integral_limits, pair_headroom
from science_ipt_runs import KB, CONTROL, data_path, digest, json_dump, prepare
from science_ipt_weights import write_csv


LOSSES = (0., .0001, .001, .005, .01)


def audit(path, fixed, bins, intervals):
    with np.load(path, allow_pickle=False) as z:
        u = json.loads(str(z["params_json"]))["thf"]["U"]
        w, nu, n = z["w"], z["nu"], z["n_f"]
        if float(z["T_K"]) != 11.6 or not np.array_equal(w, np.arange(-1200, 1201)/4):
            raise ValueError("This diagnostic assumes the 11.6 K, 0.25 meV grid")
        dw = np.full(len(w), w[1] - w[0])
        dw[[0, -1]] /= 2
        af = z["A_f"].astype(float) / 4
        rho = -z["sigma"].imag.astype(float) / np.pi
        a, s = af * dw, rho * dw
    left = (af[:, :-1] + af[:, 1:]) * .125
    right = (rho[:, :-1] + rho[:, 1:]) * .125
    extras = {}
    for loss, invalid, l, h, il, margin, slack in integral_limits(
            w, left, right, intervals, 1/(KB*11.6), u, LOSSES):
        tag = str(round(loss*10000))
        extras.update({f"mass_fail_{tag}": invalid, f"lo_{tag}": l, f"hi_{tag}": h,
                       f"I_{tag}": il, f"slack_{tag}": margin, f"moment_slack_{tag}": slack})
    i = collision_integral(a, s, fixed)
    lower = collision_integral(a, s, bins)
    head = pair_headroom(n)
    robust = pair_headroom(n, .0005)
    # I <= 7 U (n²-Dmin); lost or additional tails have the opposite sign.
    # The stress test only assumes at least 99% of each estimated bin mass.
    for j, target in enumerate(np.round(nu, 1)):
        yield dict(model=path.stem, nu=target, n=n[j], u=u, mass=a[j].sum(),
                   s_mass=s[j].sum(), I=i[j], I_lower=lower[j],
                   D_window=n[j]**2-i[j]/(7*u), margin=head[j]-i[j]/(7*u),
                   bin_margin=robust[j]-lower[j]/(7*u),
                   stress_margin=robust[j]-.99**2*lower[j]/(7*u),
                   erosion=1-np.sqrt(7*u*robust[j]/lower[j]),
                   moment_gap=s[j].sum() - (7*u*u*n[j]*(1-n[j]) - 6*u*lower[j]),
                   **{k: v[j].item() for k, v in extras.items()})


def stats(rows):
    neg = [r for r in rows if r["stress_margin"] < -1e-8]
    sensitivity = {}
    for loss in LOSSES:
        tag = str(round(loss*10000))
        valid = [r for r in rows if not r[f"mass_fail_{tag}"]]
        impossible = [r for r in valid if r[f"slack_{tag}"] < -1e-8]
        bad_moment = [r for r in valid if r[f"moment_slack_{tag}"] < -1e-5]
        sensitivity[str(loss)] = dict(
            excessive_mass=len(rows)-len(valid), pair=len(impossible),
            maps_pair=len({r["model"] for r in impossible}), moment=len(bad_moment),
            total=len(rows)-len(valid)+len({(r["model"], r["nu"]) for r in impossible+bad_moment}))
    return dict(rows=len(rows), maps=len(set(r["model"] for r in rows)),
                interval_limits=sensitivity,
                center=sum(int(r["margin"] < -1e-8) for r in rows),
                movable=sum(int(r["bin_margin"] < -1e-8) for r in rows),
                stress=len(neg), maps_stress=len(set(r["model"] for r in neg)),
                moment=sum(int(r["moment_gap"] > 1e-6) for r in rows),
                weight_good_stress=sum(int(abs(r["mass"]-1)<.001) for r in neg),
                worst=min(rows, key=lambda r: r["stress_margin"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    files = sorted((data_path() / "theory/ipt").glob("*.npz"))
    if len(files) != 86:
        p.error("Use the pinned snapshot")
    prepare(a.out, data_hash={path.name: digest(path) for path in files}, beta=1/(KB*11.6),
            width=.125, density_tolerance=.0005, lower_mass=.99, losses=LOSSES, rng=None)
    w = np.arange(-1200, 1201)/4
    fixed, bins = (bin_kernel(w, 1/(KB*11.6), half) for half in (0., .125))
    intervals = bin_kernel(w[1:] - .125, 1/(KB*11.6), .125)
    rows = [r for path in files for r in audit(path, fixed, bins, intervals)]
    write_csv(a.out / "certificate.csv", rows)
    control = [r for r in rows if r["model"] == CONTROL]
    out = dict(all=stats(rows), control=stats(control),
               by_eps={str(eps): stats([r for r in rows if r["model"].endswith("eps"+str(eps))])
                     for eps in [4, 6, 8, 10] if any(r["model"].endswith("eps"+str(eps)) for r in rows)})
    json_dump(a.out / "summary.json", out)
    print(out["all"]["interval_limits"])
    print("Control", out["control"]["interval_limits"])
    print("Control flagged", [r["nu"] for r in control if r["stress_margin"] < -1e-8])


if __name__ == "__main__":
    main()
