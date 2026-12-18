"""Crippa local spectra at a common STM resolution. Do not alter the state temperature."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import scipy

from cascade_science.qmc_spectra import TEMPERATURE, read_local
from science_ipt_runs import DATA_ID, ROOT, data_path, digest, json_dump
from science_ipt_stm import kernel
from science_ipt_stm_predict import SETTINGS, SOURCES, sampling
from science_ipt_weights import write_csv

NEW = "1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc"


def record(out, sources, **settings):
    """Save both the active snapshot and the one used for older IPT state banks."""
    root = data_path()
    if (out.resolve().is_relative_to(root.resolve()) or
            out.resolve().is_relative_to((ROOT/"data").resolve())):
        raise ValueError("Results must be outside the input tree")
    if not (root/"theory/qmc/cascade_plot_3/aw_tot.dat").is_file():
        raise ValueError("Need the 1f0c22f snapshot")
    out.mkdir(parents=True, exist_ok=False)
    revision = os.getenv("STUDY_REVISION") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    paths = {Path(f).resolve() for module in tuple(sys.modules.values())
             if (f := getattr(module, "__file__", None)) and str(f).endswith(".py")}
    scripts = {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)
               if any(p.is_relative_to(ROOT/d) for d in ("src", "external", "scripts"))}
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), cpu)
    json_dump(out/"run.json", dict(command=sys.argv, revision=revision, data=NEW,
              ipt_atlas_snapshot=DATA_ID, platform=platform.platform(), cpu=cpu, seed=None,
              python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
              uv_lock=digest(ROOT/"uv.lock"), source=scripts, inputs=sources, settings=settings))


def read_stm(sources):
    raw = {}
    for key, rel in SOURCES.items():
        file = data_path()/"experiment"/rel
        sources[rel] = digest(file)
        with np.load(file, allow_pickle=False) as f:
            raw[key] = {k: f[k] for k in ("gate", "bias", "didv")}
    return raw


def finish(out):
    json_dump(out/"digest.json", {p.name: digest(p) for p in sorted(out.iterdir())
                                  if p.is_file() and p.name != "digest.json"})


def checked(source, sources):
    listing = source/"digest.json"
    sources[str(listing)] = digest(listing)
    for k, h in json.loads(listing.read_text()).items():
        if Path(k).name != k or digest(source/k) != h:
            raise ValueError(f"Invalid or changed input: {k}")
    run = json.loads((source/"run.json").read_text())
    if run["data"] != NEW:
        raise ValueError("Mismatched data release")
    return run["settings"]


def cross(step, devices=((6., 1.), (.25, .5))):
    """Unit area, centered first harmonic response, including rms modulation."""
    k = np.ones(1)
    for t, v in devices:
        k = np.convolve(k, kernel(step, t, v, nodes=192))
    if len(k) % 2 != 1 or not np.allclose(k, k[::-1], atol=1.e-14, rtol=0):
        raise ArithmeticError("Instrument kernel must be centered")
    z = (np.arange(len(k))-len(k)//2)*step
    return z, k/k.sum()


def diagnostics(raw):
    m, n, a = raw.integrals()
    return [dict(group=raw.group, temp=TEMPERATURE[raw.group], nu=x, weight=m[i],
                 occupied=n[i], inferred=None if a is None else a[i],
                 error=None if a is None else a[i]-x)
            for i, x in enumerate(raw.x)]


def collect(raw, opt, w, y):
    """Test the independent quadrature and the two-stage sampling of the bank."""
    fine = cross(opt.step/2)
    y2 = raw.measure(w, *fine)
    grid = np.arange(-200, 201)*.25
    op, _ = sampling(grid, opt, oh=False)
    y3 = raw.measure(grid, *cross(opt.step, [(6., 1.)]))@op.T
    def rel(b):
        return float(np.max(np.abs(y-b)/np.max(y, axis=1, keepdims=True)))
    return dict(fine_error=rel(y2), bank_error=rel(y3))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    root = data_path()/"theory/qmc"
    files = {f.relative_to(data_path()).as_posix(): digest(f)
             for f in sorted(root.rglob("*")) if f.is_file() and not f.name.startswith(".")}
    opt = SETTINGS["main"]
    w = opt.energy
    z, k = cross(opt.step)
    mid = len(k)//2
    fwhm = float(2*np.interp(.5*k[mid], k[mid:][::-1], z[mid:][::-1]))
    record(args.out, files, instrument=[[6., 1.], [.25, .5]], step=opt.step,
           fwhm=fwhm, state_temperatures=TEMPERATURE, grid=w.tolist())
    print("Combined FWHM (meV)", fwhm)
    stats, counts = [], []
    for group, temp in TEMPERATURE.items():
        raw = read_local(root, group)
        counts.extend(diagnostics(raw))
        measured = raw.measure(w, z, k)
        numerics = collect(raw, opt, w, measured)
        m, n, a = raw.integrals()
        stats.append(dict(group=group, temp=temp, x0=raw.x.min(), x1=raw.x.max(),
                          mmin=m.min(), mmax=m.max(), **raw.diagnostics, **numerics))
        print(stats[-1], flush=True)
        # Store both sides in increasing |nu|, with energy reflected for h.
        grid = np.arange(39)/10
        values = dict(w=w, grid=grid, temperature=temp, label=group,
                      reflected=group == 5, raw_shape=raw.spectra.shape, native=measured, x=raw.x)
        for axis in ("nominal", "integral"):
            if axis == "integral" and a is None:
                continue
            for branch, sign in [("e", 1), ("h", -1)]:
                x = raw.x if axis == "nominal" else a
                x = -x[raw.x <= 0] if group == 5 else sign*x
                keep = (grid >= x.min()-1.e-12) & (grid <= x.max()+1.e-12)
                profiles, gaps = raw.sample(measured, grid[keep], integral=axis == "integral", side=sign)
                full = np.full((len(grid), len(w)), np.nan)
                distance = np.full(len(grid), np.nan)
                full[keep], distance[keep] = profiles, gaps
                values[f"{branch}_{axis}"] = full
                values[f"gap_{branch}_{axis}"] = distance
        np.savez(args.out/f"local{group}.npz", **values)
    write_csv(args.out/"integrals.csv", counts)
    write_csv(args.out/"summary.csv", stats)
    finish(args.out)


if __name__ == "__main__":
    main()
