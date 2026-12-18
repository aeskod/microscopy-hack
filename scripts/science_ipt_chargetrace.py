"""Independent Fock, CT-HYB and one-particle charge-moment controls."""
import argparse
from pathlib import Path

import numpy as np

from cascade_science.charge_moments import certify, statistics
from cascade_science.charge_trace import exact, observables, validate
from cascade_science.cthyb import discrete_bath, simulate
from cascade_science.exact_impurity import solve
from cascade_science.ipt_box import SCALE
from cascade_science.ipt_reference import Matsubara
from science_ipt_cthyb import axis_cases, describe
from science_ipt_ctcheck import read
from science_ipt_moments import RULES
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv


CASES = [(1., 58.16, mu, 2., 13.) for mu in (0., 6., 25., 47., 88., 117., 159., 198.)]
CASES += [(1., 58.16, -mu, -2., 13.) for mu in (0., 6., 25., 47., 88., 117., 159., 198.)]
CASES += [(1., 58.16, 78., 0., 2.), (1., 58.16, 0., 0., 6.), (1., 58.16, 78., 0., 0.),
          (.25, 58.16, 83., 2., 5.), (.1, 8.5, -2., -3.5, 4.), (2., 13., 9., -7., 2.5)]
DIRECT = (0, 4, 6, 16, 17, 19)
TARGETS = (.1, .6, .8, 1.7, 1.8, 2., 2.8, 3.3)


def controls(out):
    results, trials = [], []
    for i, params in enumerate(CASES):
        beta, u, mu, bath, v = params
        ref = exact(*params)
        o, first, errors = validate(ref, *params)
        a = solve(8, *params)
        errors["equal_n"], errors["equal_D"] = o["n"]-a.n, o["D"]-a.pair
        errors["equal_hop"] = ref.hopping-a.mixing*v/8
        if max(abs(v) for v in errors.values()) > 5.e-8:
            raise ArithmeticError("Symmetry reduction changed exact result")
        results.append(dict(case=i, beta=beta, u=u, mu=mu, bath=bath, v=v,
                            hopping=ref.hopping, weighted=ref.weighted_hopping, first=first, **o,
                            **{f"p{j}": p for j, p in enumerate(ref.charge)},
                            **{"error_"+k: v for k, v in errors.items()}))
        z = Matsubara(beta, 2048).z
        g = a.green(z)
        s = z+mu-7*u*(a.n-.5)-a.hybrid**2/(z-a.bath)-1/g
        for count, rule in [(256, "wide"), (512, "sharp"), (2048, "sharp"), (2048, "tight")]:
            eg, es, em = RULES[rule]
            data = statistics(g[:count], s[:count])
            r = certify(data, beta, u, eg, es, mu_f=mu, emu=em, variance=v*v)
            for k, truth in dict(**o, measured=first, required=first, difference=0.).items():
                a0, b0 = r[k].fractions()
                if not float(a0) <= truth <= float(b0):
                    raise ArithmeticError(f"Certificate failed on ED {i}, {k}: {float(a0)} {truth} {float(b0)}")
            trials.append(dict(case=i, size=count, rule=rule,
                               min_facet=min(v.b/SCALE for k, v in r.items() if k[0] in "PH"),
                               first=first, measured_lo=r["measured"].a/SCALE,
                               measured_hi=r["measured"].b/SCALE, required_lo=r["required"].a/SCALE,
                               required_hi=r["required"].b/SCALE))
        print(i, first, max(map(abs, errors.values())), flush=True)
    write_csv(out/"direct.csv", results)
    write_csv(out/"coverage.csv", trials)


def targets(a, reference):
    truth = read(reference/"direct.csv")
    for i in DIRECT:
        beta, u, mu, e, v = CASES[i]
        r = truth[i]
        if (int(r["case"]) != i or tuple(float(r[k]) for k in ("beta", "u", "mu", "bath", "v")) != CASES[i]):
            raise ArithmeticError("Mismatched direct trace")
        yield f"ed_{i}", beta, u, mu, discrete_bath(beta, [e], [v], a.intervals), r, {}
    for key, nf, beta, u, mu, table, n, d, _, run in axis_cases(a.root/"axis2/control", TARGETS,
                                                              a.intervals, a.root/"qmc"):
        if nf != 8:
            raise ArithmeticError("Expected eight flavors")
        yield "lattice_"+key, beta, u, mu, table, {}, dict(**run, ipt_n=n, ipt_D=d)


def direct_sampling(samples, beta, u, mu):
    n, pair, order = samples.samples.transpose((2, 0, 1))
    o = observables(samples.shells)
    if max(np.max(abs(o["n"]-n)), np.max(abs(o["D"]-pair))) > 1.e-8:
        raise ArithmeticError("Histogram does not reconstruct tracked occupation and overlap")
    # Linear functionals keep between-observable correlations within each chain.
    linear = {k: v for k, v in o.items() if k in ("n", "D", "triple") or k.startswith(("P", "H"))}
    linear.update(hopping=-2*order/(8*beta), weighted=samples.weighted_hopping)
    vals = np.stack(list(linear.values()), axis=-1)
    mean, se, ratio, drift, se_drift = describe(vals)
    p = samples.shells.mean(axis=(0, 1))
    pooled = observables(p)
    block = samples.shells.mean(axis=1)
    leave = observables((block.sum(axis=0)-block)/(len(block)-1))
    weighted = samples.weighted_hopping.mean(axis=1)

    def first(stats, hopping):
        return (u*7*(stats["n"]-.5)-mu)*stats["mass"]+u*stats["skew"]+hopping

    full = first(pooled, weighted.mean())
    deleted = first(leave, (weighted.sum()-weighted)/(len(weighted)-1))
    pseudo = len(weighted)*full-(len(weighted)-1)*deleted
    rows = [dict(key=k, value=mean[j], se=se[j], split=ratio[j], drift=drift[j], drift_se=se_drift[j])
            for j, k in enumerate(linear)]
    rows.append(dict(key="first", value=pseudo.mean(), se=pseudo.std(ddof=1)/np.sqrt(len(pseudo)),
                     split=None, drift=None, drift_se=None))
    return rows, p, full


def sample(a):
    path = a.root/"charge_direct"
    files = [path/"direct.csv", a.root/"axis2/control/run.json", a.root/"axis2/control/axis.csv"]
    settings = {k: v for k, v in vars(a).items() if k not in ("out", "root")}
    prepare(a.out, inputs={str(f): digest(f) for f in files}, params=settings,
            direct=DIRECT, lattice=TARGETS)
    all_rows, details = [], {}
    for j, (case, beta, u, mu, bath, ref, diag) in enumerate(targets(a, path)):
        data = simulate(beta, u, mu, bath, seed=a.seed+j, chains=a.chains, workers=a.workers,
                        warm=a.warm, blocks=a.blocks, draws=a.draws, skip=a.skip, frequencies=0,
                        measure_charge=True)
        rows, dist, plug = direct_sampling(data, beta, u, mu)
        np.savez_compressed(a.out/f"{case}.npz", beta=beta, u=u, mu=mu, bath=bath, samples=data.samples,
                            charge=data.shells, weighted=data.weighted_hopping, acceptance=data.acceptance)
        for entry in rows:
            key = entry["key"]
            truth = float(ref[key]) if ref else None
            z = (entry["value"]-truth)/entry["se"] if truth is not None and entry["se"] else None
            all_rows.append(dict(case=case, beta=beta, u=u, mu=mu, seed=a.seed+j, exact=truth, z=z, **entry))
        details[case] = dict(charge=list(dist), first_plugin=plug, **diag)
        print(case, rows[-1]["value"], rows[-1]["se"], max(r["split"] for r in rows[:-1]), flush=True)
    write_csv(a.out/"direct.csv", all_rows)
    json_dump(a.out/"diagnostics.json", details)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--ct", action="store_true")
    for k, v in dict(seed=3500001, chains=16, workers=3, warm=5000, blocks=40,
                     draws=750, skip=64, intervals=32768).items():
        ap.add_argument("--"+k, type=int, default=v)
    a = ap.parse_args()
    if a.ct:
        if min(a.chains, a.blocks) < 4:
            ap.error("Need at least four chains and blocks")
        sample(a)
    else:
        prepare(a.out, cases=CASES, rules=RULES, seed=None)
        controls(a.out)


if __name__ == "__main__":
    main()
