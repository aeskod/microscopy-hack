"""Resolve the positive and negative high-energy bands of interacting finite impurities."""
import argparse
from pathlib import Path

from cascade_science.tail_probe import Shell, probe
from science_ipt_runs import prepare
from science_ipt_weights import write_csv

CASES = {
    "two": (2, 2., .39, "both"),
    "three": (3, 2., .64, "both"),
    "four": (4, 2., -.87, "both"),
    "even": (8, 2., 0., "both"),
    "eight": (8, 2., 1.36, "both"),
    "mirror": (8, 2., -1.36, "both"),
    "weak": (8, .125, .9, "both"),
    "upper": (8, 2., 1.36, "plus"),
    "lower": (8, 2., 1.36, "minus"),
    "four_upper": (4, 2., .87, "plus"),
    "four_lower": (4, 2., .87, "minus"),
    "free_pair": (2, 2., .39, "fixed"),
}


def problem(name, r):
    n, beta, mu, mode = CASES[name]
    if mode == "both":
        levels, weights = (r, -r), (1/r, 1/r)
    elif mode == "fixed":
        levels, weights = (-.8, .5), (.32, .11)
    else:
        levels, weights = (.65, r if mode == "plus" else -r), (.41, 1/r)
    return Shell(n, beta, mu, float(r), levels, weights)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--radii", nargs="+", type=int, default=[64, 128, 256, 512, 1024, 2048, 4096])
    ap.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    ap.add_argument("--nodes", type=int, default=48)
    a = ap.parse_args()
    if (not 16 <= a.nodes <= 256 or a.nodes % 2 or len(a.cases) != len(set(a.cases))
            or a.radii != sorted(set(a.radii)) or not 32 <= min(a.radii) <= max(a.radii) <= 65536):
        ap.error("Select distinct cases, increasing radii and an even order")
    prepare(a.out, cases={k: CASES[k] for k in a.cases}, radii=a.radii, quadrature=a.nodes,
            seed=None, energy_unit="U", reference="gt", controls="fock for N<=4")
    table = []
    for name in a.cases:
        for r in a.radii:
            q = problem(name, r)
            result = probe(q, nodes=a.nodes)
            cross = 0.
            if q.n <= 4:
                direct = probe(q, "fock", a.nodes)
                cross = max(abs(result[k]-direct[k]) for k in result)
            row = dict(case=name, flavors=q.n, beta=q.beta, mu=q.mu, radius=r, fock_error=cross,
                       fock=bool(q.n <= 4), **result)
            table.append(row)
            print(name, r, *(f'{result[k]:.8g}' for k in (
                "n", "c", "plus_sigma", "plus_target", "plus_ipt", "plus_ipt_target",
                "minus_sigma", "minus_target", "minus_ipt", "minus_ipt_target")),
                result["eom"], cross, flush=True)
        write_csv(a.out/(name+".csv"), [v for v in table if v["case"] == name])
    write_csv(a.out/"probe.csv", table)
    print(len(table), flush=True)


if __name__ == "__main__":
    main()
