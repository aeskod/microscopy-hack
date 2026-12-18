"""Fresh serial CUDA sweeps and saved-state checks over the released parameter atlas."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from cascade_science.thf_reference import Lattice, Model
from science_ipt_replay import evaluate
from science_ipt_runs import (CONTROL, ORIGINAL, ROOT, data_path, digest, json_dump,
                              model_env, prepare)
from science_ipt_weights import write_csv


class FixedLattice:
    """Evaluate the full density on CUDA with no motion of the supplied mu."""

    def __init__(self, w, beta):
        import thf
        from ipt_gpu import symmetric
        self.w = w
        self.lat = symmetric.Workspace(*thf.sample_BZ_direct(6), w, beta, 1.)

    def green_sum(self, mu, sig, h, nf):
        shifts = tuple(h[x, x].real for x in (0, 4, 8)) + (h[0, 8].real,)
        x, obs = self.lat.evaluate(0., sig, shifts, nf, mu, 1e6, True)
        if x != mu:
            raise ArithmeticError("Replay moved the supplied chemical potential")
        return obs


def process(out, model, modes):
    sys.path.insert(0, str(ORIGINAL))
    import dmft_ipt as original
    import simulate_gpu
    with np.load(data_path()/"theory/ipt"/(model+".npz"), allow_pickle=False) as z:
        p = Model.from_params(json.loads(str(z["params_json"]))["thf"])
        ref = {round(x, 1): (a, c) for x, a, c in zip(z["nu"], z["A_f"], z["A_c"], strict=True)}
    if p.u != original.U or original.TERMS != {"lmf"}:
        raise ValueError("Inconsistent runtime parameters")
    cfg = dict(T=11.6, sample_len=6, eta=.25)
    lat = FixedLattice(original.grid(300., .25), 1/(11.6*original.KB))
    independent = Lattice.build(p, 6)
    rows, status = [], {}
    for mode in modes:
        folder = out/mode
        original.rng = np.random.default_rng(1)
        flags = [] if mode == "fp64" else ["--"+mode]
        sys.argv = ["simulate_gpu.py", "sweep", *flags, "--start", "0", "--stop", "4",
                    "--step", ".1", "--dir", str(folder), "--maxit", "200", "--eta", ".25", "--fill"]
        failed, hashes = [], {}
        with (out/f"{mode}.log").open("x") as log, redirect_stdout(log), redirect_stderr(log):
            try:
                code = simulate_gpu.main()
            except RuntimeError as exc:
                if not str(exc).startswith("All attempts failed at nu "):
                    raise
                # forward stopped before fill. Keep every result actually written.
                code = 2
                print(str(exc), flush=True)
        for nu in np.arange(41)/10:
            file = folder / f"nu_{nu:+.2f}.npz"
            if not file.exists() and code == 2:
                failed.append(dict(nu=nu, error="Sweep stopped before fill"))
                continue
            hashes[file.name] = digest(file)
            with np.load(file, allow_pickle=False) as z:
                try:
                    entry = evaluate(z, nu, p, cfg, lat, independent, ref)
                except (ValueError, FloatingPointError, ZeroDivisionError) as exc:
                    if str(exc) == "Wrong grid or model":
                        raise
                    failed.append(dict(nu=nu, error=str(exc)))
                    continue
                rows.append(dict(model=model, mode=mode, released=nu in ref, **entry))
        status[mode] = dict(code=code, args=sys.argv, failures=failed, hashes=hashes)
    json_dump(out/"status.json", status)
    write_csv(out/"replay.csv", rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--modes", nargs="+", choices=["fp64", "mixed", "accelerated"],
                    default=["fp64", "mixed", "accelerated"])
    ap.add_argument("--single", help=argparse.SUPPRESS)
    ap.add_argument("--models", nargs="+", help="Subset, filenames without extension")
    ap.add_argument("--resume-from", type=Path, help="Reuse completed maps after checking their inputs")
    a = ap.parse_args()
    files = sorted((data_path()/"theory/ipt").glob("*.npz"), key=lambda x: (x.stem != CONTROL, x.name))
    if a.single:
        if a.single not in {p.stem for p in files}:
            ap.error("Unexpected input")
        process(a.out, a.single, a.modes)
        return
    if a.models:
        files = [p for p in files if p.stem in a.models]
        if len(files) != len(a.models):
            ap.error("Unexpected model list")
    if not files or len(set(a.modes)) != len(a.modes):
        ap.error("Missing models or duplicate engines")
    prepare(a.out, hashes={f.name: digest(f) for f in files}, modes=a.modes,
            seed=1, retries=[1001, 1002], extra=[2000, 2001], grid=[0., 4., .1])
    rows, failed, carried = [], [], {}
    if a.resume_from:
        old = json.loads((a.resume_from/"run.json").read_text())
        new = json.loads((a.out/"run.json").read_text())
        same_source = all(old["source"][k] == v for k, v in new["source"].items()
                          if k.startswith(("src/ipt_gpu/", "external/tbg-ipt/src/")) or k in
                          ("scripts/simulate_gpu.py", "scripts/science_ipt_replay.py",
                           "scripts/science_ipt_runs.py", "src/cascade_science/thf_reference.py"))
        if old["settings"] != new["settings"] or not same_source or old["uv_lock"] != new["uv_lock"]:
            raise ValueError("Solver, replay, grid or released inputs changed")
    for f in files:
        if a.resume_from and (a.resume_from/f.stem/"replay.csv").exists():
            prev = a.resume_from/f.stem
            state = json.loads((prev/"status.json").read_text())
            for mode in a.modes:
                if (len(state[mode]["hashes"]) != 41 or
                        any(digest(prev/mode/k) != h for k, h in state[mode]["hashes"].items())):
                    raise ValueError("Invalid checkpoints")
            with (prev/"replay.csv").open() as source:
                batch = list(csv.DictReader(source))
            if any(r["model"] != f.stem for r in batch):
                raise ValueError("Wrong prior map")
            rows.extend(batch)
            carried[f.stem] = dict(path=str(prev), sha256=digest(prev/"replay.csv"))
            continue
        out = a.out/f.stem
        out.mkdir()
        env = model_env(f.stem, out)
        with (out/"driver.log").open("x") as log:
            cmd = [sys.executable, str(Path(__file__).resolve()), str(out.resolve()), "--single",
                   f.stem, "--modes", *a.modes]
            r = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode:
            failed.append(f.stem)
            print(f.stem, "failed", r.returncode, flush=True)
            if f.stem == CONTROL or len(failed) > 3:
                raise RuntimeError(f"Inspect {out}/driver.log")
            continue
        with (out/"replay.csv").open() as source:
            batch = list(csv.DictReader(source))
        print(f.stem, len(batch), sum(r["verified"] == "True" for r in batch), flush=True)
        rows.extend(batch)
    write_csv(a.out/"replay.csv", rows)
    json_dump(a.out/"carried.json", carried)
    json_dump(a.out/"failed.json", failed)


if __name__ == "__main__":
    main()
