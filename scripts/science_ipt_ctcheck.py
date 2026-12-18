"""Independent, frozen-bath checks on CT-HYB DMFT. No refitting of the trajectories."""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from cascade_science.bath import hybridization
from cascade_science.ctdmft import project
from cascade_science.exact_impurity import solve
from cascade_science.impurity_projection import constrained
from cascade_science.ipt_reference import Matsubara, moment, pair_min
from cascade_science.thermal_filter import midpoint
from science_ipt_axis import configuration, interaction
from science_ipt_ctscan import summary
from science_ipt_runs import digest, prepare
from science_ipt_weights import write_csv


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def se(y):
    """For complex observables this is the rms distance, not a one-dimensional sigma."""
    return np.std(y, axis=0, ddof=1)/np.sqrt(len(y))


def orders(exact):
    """Expansion order from the logarithmic derivative of the partition function."""
    details = json.loads((exact/"diagnostics.json").read_text())
    rows = []
    for entry in read(exact/"results.csv"):
        if entry["key"] != "order":
            continue
        label = entry["case"]
        b, u, mu = (float(entry[k]) for k in ("beta", "u", "mu_f"))
        nf = int(entry["flavors"])
        e, v = (details[label][k] for k in ("energy", "v"))

        def log_z(scale):
            if label != "free_5":
                return solve(nf, b, u, mu, e, scale*v).log_partition
            h = np.diag(np.r_[-mu, e])
            h[0, 1:] = h[1:, 0] = np.array(v)*scale
            return nf*np.logaddexp(0., -b*np.linalg.eigvalsh(h)).sum()

        def diff(step):
            return (log_z(1+step)-log_z(1-step))/(4*step)
        measured, error = float(entry["mean"]), float(entry["se"])
        ref = diff(1.e-5)
        rows.append(dict(case=label, order=measured, se=error, exact=ref, derivative_error=diff(2.e-5)-ref,
                         z=(measured-ref)/error if error else None))
    return rows


@lru_cache
def lattice(name, length, qmc):
    return configuration(name, length, qmc)


def heldout(folder, qmc):
    meta = json.loads((folder/"run.json").read_text())["settings"]
    cfg = meta["settings"]
    p, lat, hashes = lattice(cfg["model"], cfg["length"], qmc)
    p = interaction(p, cfg)
    if hashes != cfg["source_sha256"]:
        raise ValueError("Hamiltonian inputs differ")
    nu, beta = meta["nu"], cfg["beta"]
    grid = Matsubara(beta, cfg["size"])
    z = grid.z
    tests = [r for r in read(folder/"steps.csv") if r["held_out"] == "True"]
    if len(tests) != meta["verify"] or len(tests) < 2:
        raise ValueError("Incomplete held-out scan")
    with np.load(folder/"frozen.npz") as f:
        mu_f, mu_c, delta, bath = (f[k] for k in ("mu_f", "mu_c", "delta", "bath"))
    samples, green, dd, dg, inputs = [], [], [], [], []
    for r in tests:
        with np.load(folder/f"step_{int(r['step']):03d}.npz") as f:
            if not (f["mu_f"] == mu_f and f["mu_c"] == mu_c and np.array_equal(f["delta"], delta)
                    and np.array_equal(f["bath"], bath) and float(f["nu"]) == nu):
                raise ValueError("Held-out state changed")
            # The initial control and rai series only archived post-step states.
            inputs.append("delta_in" in f)
            if inputs[-1]:
                if not (f["mu_f_in"] == mu_f and f["mu_c_in"] == mu_c
                        and np.array_equal(f["delta_in"], delta) and np.array_equal(f["bath_in"], bath)):
                    raise ValueError("Held-out input changed")
            elif folder.parent.name not in {"control", "rai"}:
                raise ValueError("Missing held-out input")
            samples.append(f["samples"].mean(axis=(0, 1)))
            green.append(f["green"].mean(axis=(0, 1)))
            dd.append(f["delta_out"]-delta)
            dg.append(f["dg"])
    if any(inputs) and not all(inputs):
        raise ValueError("Partially archived inputs")
    green, dd, dg = map(np.array, (green, dd, dg))
    values = np.array(samples)
    n, d, order = values.mean(axis=0)
    obs = green.mean(axis=0)
    if not nu:
        obs = 1j*obs.imag
        d, n = d-n+.5, .5
    mass = moment(n, d, p.u)
    level = float(mu_f)-7*p.u*(n-.5)
    record = summary(folder)
    summary_row = {k: v for k, v in record.items() if not k.startswith("se_")}
    summary_row.update({k: v for k, v in record.items() if k.startswith("se_")})
    for key in ("dnf_lat", "dnf_proj", "order"):
        summary_row["se_"+key] = se([float(r[key]) for r in tests])
    mid, truncation = midpoint(green, beta)
    lat_charge = np.array([float(row["dcharge"])+8*float(row["dnf_lat"]) for row in tests])
    row = dict(series=folder.parent.name, nu=nu, **summary_row, heldout=len(tests), input_archived=all(inputs),
               frozen=digest(folder/"frozen.npz"), charge_lat=lat_charge.mean(),
               se_charge_lat=se(lat_charge), se_delta_max=se(dd).max(), se_green_max=se(dg).max(),
               delta_plus_2se=np.max(abs(dd.mean(axis=0))+2*se(dd)),
               green_plus_2se=np.max(abs(dg.mean(axis=0))+2*se(dg)),
               margin_pooled=d-pair_min(n), mid=mid.mean(), se_mid=se(mid), mid_truncation=truncation,
               min_bath=bath.min(), bath_mass_error=bath[0]+bath[-1]-lat.variance,
               raw_n=values[:, 0].mean(), se_raw_n=se(values[:, 0]))
    fits = []
    for trial, support, spacing, stride in (("pooled", meta["support"], meta["spacing"], meta["stride"]),
                                            ("odd_test", 750., .5, 2), ("compact", 250., 2., 1)):
        if trial == "pooled" and meta.get("enforce", False):
            fit_result = constrained(grid, float(mu_f), p.u, delta, obs, n, d,
                                     support=support, spacing=spacing, stride=stride)
            if not fit_result.accepted:
                raise ArithmeticError("Equal-time fit failed")
            sigma = fit_result.sigma
        else:
            sigma = project(z, level, mass, delta, obs, support, spacing, stride)
        if not nu:
            sigma = 1j*sigma.imag
        fitted = 1/(z+level-sigma-delta)
        out, gf, gc = hybridization(lat, z, float(mu_c), cfg["gamma"], level, sigma)
        predicted_k = -8*beta*grid.trace(delta*fitted)
        n_proj, n_lat = grid.occ(fitted), grid.occ(gf)
        ddiff = n*n+grid.trace(sigma*fitted)/(7*p.u)-d
        fit = dict(series=folder.parent.name, nu=nu, trial=trial, verified=record["verified"],
                   dn_projected=n_proj-n, dn_lattice=n_lat-n, dD_eom=ddiff,
                   dD_self=n_proj*n_proj-n*n+ddiff, projected_order=predicted_k,
                   dorder=predicted_k-order, dcharge_lat=8*(n_lat-.5)+16*grid.trace(gc)-nu,
                   dd_max=abs(out-delta).max(), dg_max=abs(gf[:len(obs)]-obs).max(),
                   rms_odd=np.sqrt(np.mean(abs(fitted[1:len(obs):2]-obs[1::2])**2)),
                   se_odd=np.sqrt(np.mean(se(green)[1::2]**2)),
                   s0_re=sigma[0].real, s0_im=sigma[0].imag,
                   mid_projected=midpoint(fitted, beta, 8, 16)[0], mid_lattice=midpoint(gf, beta, 8, 16)[0])
        fits.append(fit)
        if trial == "pooled":
            vector = dict(green=green, impurity=fitted, gf=gf, gc=gc, z=z, sigma=sigma)
    return row, fits, vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("scans", type=Path, nargs="+")
    parser.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    parser.add_argument("--exact", type=Path, default=Path("outputs/ct/exact"))
    a = parser.parse_args()
    if len({x.name for x in a.scans}) != len(a.scans):
        parser.error("Use distinct series names")
    sources = [x for folder in a.scans for x in (folder/"run.json", folder/"scan.csv", folder/"failures.json")]
    sources.extend([a.exact/"results.csv", a.exact/"diagnostics.json"])
    prepare(a.out, inputs={str(f): digest(f) for f in sources}, seed=None)
    table, tests = [], []
    for folder in a.scans:
        for r in read(folder/"scan.csv"):
            label = f"{float(r['nu']):+.4f}"
            row, fits, vector = heldout(folder/label, a.qmc)
            if r["verified"] != str(row["verified"]):
                raise ArithmeticError("Classification changed")
            table.append(row)
            tests.extend(fits)
            np.savez_compressed(a.out/f"{folder.name}_{label}.npz", **vector)
        sub = [r for r in table if r["series"] == folder.name]
        print(folder.name, len(sub), sum(r["verified"] for r in sub),
              *(round(max(abs(r[k]) for r in sub), 7) for k in
                ["charge_lat", "mean_green_max", "mean_delta_max", "dnf_proj"]), flush=True)
    write_csv(a.out/"checks.csv", table)
    write_csv(a.out/"projection.csv", tests)
    write_csv(a.out/"orders.csv", orders(a.exact))


if __name__ == "__main__":
    main()
