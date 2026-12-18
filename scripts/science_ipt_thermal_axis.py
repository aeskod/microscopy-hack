"""Prepare unconstrained-radial-mesh IPT trajectories and independent CT-HYB seeds."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cascade_science.bath import bath_second
from cascade_science.thermal_hexagon import ThermalHexagon
from cascade_science.thf_reference import Problem
from science_ipt_axis import configuration, run
from science_ipt_runs import CANDIDATE, CONTROL, KB, SCREEN, prepare


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", choices=(CONTROL, SCREEN, CANDIDATE), default=CONTROL)
    ap.add_argument("--order", type=int, default=120)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--gamma", type=float, default=1.)
    ap.add_argument("--temperature", type=float, default=11.6)
    ap.add_argument("--targets", nargs="+", type=float, default=(np.arange(11)/10).tolist())
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--start", choices=("continue", "pole", "zero", "weak"), default="continue")
    a = ap.parse_args()
    if (not 32 <= a.order <= 4096 or not 128 <= a.size <= 8192 or not 1 <= a.temperature <= 200
            or not 0 <= a.gamma <= 50 or len({round(t, 4) for t in a.targets}) != len(a.targets)
            or not all(abs(t) <= 4 for t in a.targets)):
        ap.error("Check lattice resolution, energy, temperature and uniqueness of the fillings")
    if a.reverse:
        a.targets.reverse()
    p, _, source = configuration(a.model, 1, None)
    lat = ThermalHexagon(p, a.order, not a.full)
    second = bath_second(lat)
    if abs(second-lat.bath_moment) > 2.e-8 or abs(lat.area-1) > 1.e-10:
        raise ArithmeticError("The third bath coefficient or normalization changed")
    beta = 1/(KB*a.temperature)
    settings = dict(tol=1.e-8, mix=.25, depth=5, maxit=450, start=a.start)
    prepare(a.out, parameters=asdict(p), source_sha256=source, length=None, radial_order=a.order,
            reduced=not a.full, beta=beta, temperature=a.temperature, gamma=a.gamma, size=a.size,
            model=a.model, convention="bare", targets=a.targets, rng=None, area=lat.area,
            bath_mass=lat.variance, bath_second=second, **settings)
    problem = Problem(p, lat, beta, a.size, a.gamma)
    run(a.out, problem, a.targets, **settings)


if __name__ == "__main__":
    main()
