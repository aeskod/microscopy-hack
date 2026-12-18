"""Scan independent targets, keeping failures and held-out CT-HYB residuals."""
import argparse
from contextlib import redirect_stdout
import csv
from pathlib import Path
import traceback

import numpy as np

from science_ipt_ctdmft import run
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_weights import write_csv


def summary(folder):
    with (folder / "steps.csv").open() as source:
        rows = list(csv.DictReader(source))
    tests = [r for r in rows if r["held_out"] == "True"]
    delta, green = [], []
    for r in tests:
        with np.load(folder / f"step_{int(r['step']):03d}.npz", allow_pickle=False) as data:
            delta.append(data["delta_out"] - data["delta"])
            green.append(data["dg"])
    out = {k: np.mean([float(r[k]) for r in tests]) for k in tests[0] if k not in ("step", "held_out")}
    out.update(mean_delta_max=abs(np.mean(delta, axis=0)).max(),
               mean_green_max=abs(np.mean(green, axis=0)).max())
    for key in ["n", "pair", "dcharge", "dhartree", "s0_re", "s0_im", "g0_re", "g0_im"]:
        out["se_"+key] = np.std([float(r[key]) for r in tests], ddof=1) / np.sqrt(len(tests))
    out["verified"] = bool(abs(out["dcharge"]) < .015 and abs(out["dhartree"]) < .5 and
                           out["mean_delta_max"] < .075 and out["mean_green_max"] < .005 and
                           abs(out["dnf_proj"]) < .003)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("axis", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    ap.add_argument("--enforce", action="store_true", help="Constrain both equal-time moments")
    ap.add_argument("--targets", type=float, nargs="+", default=(np.arange(39)/10).tolist())
    for key, v in dict(steps=48, average=18, verify=6, chains=8, workers=8, warm=1800,
                       blocks=10, draws=420, skip=48, frequencies=32, scale=5, intervals=8192,
                       seed=730001, stride=1, support=500., spacing=1., mix=.45).items():
        ap.add_argument("--"+key, type=type(v), default=v)
    a = ap.parse_args()
    if (not 0 < a.mix <= 1 or a.chains < 2 or not 0 <= a.average <= a.steps or
            a.verify < 2 or a.steps + a.verify >= 1000 or
            len(set(round(x, 4) for x in a.targets)) != len(a.targets)):
        ap.error("Invalid trajectory or duplicate targets")
    cfg = {k: v for k, v in vars(a).items() if k not in ("axis", "qmc", "out")}
    prepare(a.out, axis=str(a.axis), inputs=digest(a.axis / "run.json"), **cfg)
    table, failures = [], []
    for i, nu in enumerate(a.targets):
        tag = f"{nu:+.4f}"
        job = argparse.Namespace(**vars(a))
        job.seed += 1000*i
        job.out, job.nu, job.restart = a.out/tag, nu, None
        del job.targets
        with (a.out / (tag+".log")).open("x") as log, redirect_stdout(log):
            try:
                run(job)
                point = summary(job.out)
            except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as e:
                traceback.print_exc(file=log)
                failures.append(dict(nu=nu, error=str(e)))
                continue
        table.append(dict(nu=nu, **point))
        print(tag, point["verified"], *(round(point[k], 6) for k in
              ("mu_c", "n", "pair", "dcharge", "dhartree", "mean_delta_max", "mean_green_max",
               "dnf_proj")), flush=True)
    if table:
        write_csv(a.out / "scan.csv", table)
    json_dump(a.out / "failures.json", failures)
    print(len(table), "trajectories,", sum(r["verified"] for r in table), "verified", failures)


if __name__ == "__main__":
    main()
