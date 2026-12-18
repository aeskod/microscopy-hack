"""FP64 energy-grid experiment on every public model. Keep both spectral channels."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from cascade_science.thf_reference import Lattice, Model
from science_ipt_cuda_atlas import FixedLattice
from science_ipt_ctcheck import read
from science_ipt_replay import evaluate
from science_ipt_runs import (CONTROL, ORIGINAL, ROOT, data_path, digest, json_dump,
                              model_env, prepare)
from science_ipt_weights import write_csv

LEVELS = dict(hybrid=(.25, .25), half=(.125, .25), quarter=(.0625, .25),
              eighth=(.03125, .25), reduced=(.03125, .125),
              sixteenth=(.015625, .125), narrow=(.015625, .0625))


def single(out, name, level):
    sys.path.insert(0, str(ORIGINAL))
    import dmft_ipt as cpu
    import simulate_gpu
    h, eta = LEVELS[level]
    cfg = dict(T=11.6, sample_len=6, eta=eta)
    with np.load(data_path()/"theory/ipt"/(name+".npz"), allow_pickle=False) as z:
        p = Model.from_params(json.loads(str(z["params_json"]))["thf"])
        ref = {round(x, 1): (a, c) for x, a, c in zip(z["nu"], z["A_f"], z["A_c"], strict=True)}
    if p.u != cpu.U or cpu.TERMS != {"lmf"}:
        raise ValueError("Changed model")
    w = cpu.grid(300., h)
    lat = FixedLattice(w, 1/(11.6*cpu.KB))
    independent = Lattice.build(p, 6)
    rows, failed, spectra, hashes = [], [], [], {}
    # The checkpoints produced in this private scratch directory are transformed into
    # the compact output below. Keep the complex impurity and both spectral measures.
    with TemporaryDirectory(dir=out) as parent:
        scratch = str(Path(parent)/"sweep")
        sys.argv = ["simulate_gpu.py", "sweep", "--hybrid", "--start", "0", "--stop", "4",
                    "--step", ".1", "--dir", scratch, "--maxit", "200", "--eta", str(eta),
                    "--dw", str(h), "--fill"]
        with (out/"log.txt").open("x") as log, redirect_stdout(log), redirect_stderr(log):
            try:
                code = simulate_gpu.main()
            except RuntimeError as exc:
                if not str(exc).startswith("All attempts failed at nu "):
                    raise
                print(str(exc), flush=True)
                code = 2
        for nu in np.arange(41)/10:
            file = Path(scratch)/f"nu_{nu:+.2f}.npz"
            if not file.exists() and code == 2:
                failed.append(dict(nu=nu, error="Missing state", released=bool(nu in ref)))
                continue
            hashes[file.name] = digest(file)
            with np.load(file, allow_pickle=False) as z:
                try:
                    entry = evaluate(z, nu, p, cfg, lat, independent, ref)
                except (ValueError, ArithmeticError) as exc:
                    if str(exc) == "Wrong grid or model":
                        raise
                    failed.append(dict(nu=nu, error=str(exc), released=bool(nu in ref)))
                    continue
                g = z["Gloc"]
                spectra.append((-g[:, 8:].imag.sum(1)/np.pi, -g[:, :8].imag.sum(1)/np.pi,
                                z["sig"], z["dm"]))
                rows.append(dict(model=name, released=nu in ref, index=len(rows), **entry))
    if not rows:
        raise ArithmeticError("No usable output")
    f, c, s, d = map(np.stack, zip(*spectra, strict=True))
    np.savez_compressed(out/"states.npz", w=w, nu=[r["nu"] for r in rows], af=f, ac=c, sigma=s, dm=d)
    json_dump(out/"status.json", dict(code=code, failures=failed, source=hashes,
                                      saved=digest(out/"states.npz")))
    write_csv(out/"replay.csv", rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("level", choices=LEVELS)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--single", help=argparse.SUPPRESS)
    a = ap.parse_args()
    names = {f.stem: digest(f) for f in (data_path()/"theory/ipt").glob("*.npz")}
    if a.single:
        if a.single not in names:
            ap.error("Unknown map")
        single(a.out, a.single, a.level)
        return
    selection = a.models or sorted(names, key=lambda k: (k != CONTROL, k))
    if len(names) != 86 or not set(selection) <= names.keys() or len(set(selection)) != len(selection):
        ap.error("Unexpected or repeated model")
    h, eta = LEVELS[a.level]
    prepare(a.out, hashes={k: names[k] for k in selection}, seed=1, retries=[1001, 1002],
            extra=[2000, 2001], grid=[0., 4., .1], step=h, eta=eta, hybrid=True)
    rows, failures = [], {}
    for name in selection:
        target = (a.out/name).resolve()
        target.mkdir()
        env = model_env(name, target)
        cmd = [sys.executable, str(Path(__file__).resolve()), str(target), a.level, "--single", name]
        with (target/"driver.log").open("x") as log:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        batch = read(target/"replay.csv")
        failures[name] = json.loads((target/"status.json").read_text())["failures"]
        rows.extend(batch)
        print(name, len(batch), sum(r["verified"] == "True" for r in batch),
              len(failures[name]), flush=True)
    write_csv(a.out/"replay.csv", rows)
    json_dump(a.out/"failures.json", failures)


if __name__ == "__main__":
    main()
