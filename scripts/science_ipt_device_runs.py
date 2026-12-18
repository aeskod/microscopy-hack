"""Independent device-temperature sweeps with the original GPU entry point and replay."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from cascade_science.thf_reference import Lattice, Model
from science_ipt_ctcheck import read
from science_ipt_cuda_atlas import FixedLattice
from science_ipt_replay import evaluate
from science_ipt_runs import (CANDIDATE, CONTROL, SCREEN, ORIGINAL, ROOT, data_path, digest,
                              json_dump, model_env, prepare)
from science_ipt_sampling import LEVELS
from science_ipt_weights import write_csv


def run_map(a):
    sys.path.insert(0, str(ORIGINAL))
    import dmft_ipt as cpu
    import simulate_gpu

    folder, name = a.out, a.single
    p = Model.from_params(json.loads((folder/"params.json").read_text())["thf"])
    if p.u != cpu.U or cpu.TERMS != {"lmf"}:
        raise ValueError("Runtime mismatch")
    h, eta = LEVELS[a.level]
    cfg = dict(T=a.temperature, sample_len=6, eta=eta)
    w = cpu.grid(300., h)
    flags = [] if a.solver == "fp64" else ["--"+a.solver]
    targets = [round(i*a.step, 2) for i in range(round(3.8/a.step)+1)]
    lower, upper = (3.8, 0.) if a.reverse else (0., 3.8)
    args = ["simulate_gpu.py", "sweep", *flags, "--T", str(a.temperature),
            "--start", str(lower), "--stop", str(upper), "--step", str(-a.step if a.reverse else a.step),
            "--maxit", "200", "--eta", str(eta), "--dw", str(h), "--fill"]
    spectra, rows, failed, hashes = [], [], [], {}
    with TemporaryDirectory(dir=folder) as work:
        sweep = Path(work)/"sweep"
        sys.argv = args+["--dir", str(sweep)]
        start = perf_counter()
        with (folder/"sweep.log").open("x") as log, redirect_stdout(log), redirect_stderr(log):
            try:
                code = simulate_gpu.main()
            except RuntimeError as exc:
                if not str(exc).startswith("All attempts failed at nu "):
                    raise
                print(str(exc), flush=True)
                code = 2
        elapsed = perf_counter()-start
        lat = FixedLattice(w, 1/(a.temperature*cpu.KB))
        independent = Lattice.build(p, 6)
        for target in targets:
            path = sweep/f"nu_{target:+.2f}.npz"
            if not path.is_file():
                failed.append(dict(nu=target, error="missing"))
                continue
            hashes[path.name] = digest(path)
            with np.load(path, allow_pickle=False) as f:
                if str(f["params_json"]) != (folder/"params.json").read_text():
                    raise ValueError("Wrong source model")
                try:
                    with np.errstate(over="ignore"):
                        info = evaluate(f, target, p, cfg, lat, independent, None)
                except (ValueError, ArithmeticError) as exc:
                    if str(exc) == "Wrong grid or model":
                        raise
                    failed.append(dict(nu=target, error=str(exc)))
                    continue
                g = -f["Gloc"].imag/np.pi
                if not all(np.isfinite(f[key]).all() for key in ("Gloc", "dm", "sig")):
                    raise ArithmeticError("Nonfinite state")
                spectra.append((g[:, 8:].sum(1), g[:, :8].sum(1), f["sig"], f["dm"]))
                rows.append(dict(model=name, index=len(rows), iterations=len(f["hist"]),
                                 attempt=str(f["seed_from"]) if "seed_from" in f else str(f["attempt"]),
                                 **info))
    if rows:
        af, ac, sigma, dm = map(np.stack, zip(*spectra, strict=True))
        np.savez_compressed(folder/"states.npz", w=w, nu=[r["nu"] for r in rows],
                            af=af, ac=ac, sigma=sigma, dm=dm)
        write_csv(folder/"replay.csv", rows)
    json_dump(folder/"status.json", dict(code=code, source=hashes, failures=failed, args=args,
              seconds=elapsed, saved=digest(folder/"states.npz") if rows else None,
              replay=digest(folder/"replay.csv") if rows else None))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("level", choices=LEVELS)
    ap.add_argument("--temperature", type=float, default=6.)
    ap.add_argument("--step", type=float, choices=(.1, .05, .02), default=.1)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--solver", choices=("hybrid", "fp64"), default="hybrid")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--single", help=argparse.SUPPRESS)
    ap.add_argument("--reuse", type=Path)
    a = ap.parse_args()
    if a.single is not None:
        if a.single != a.out.name:
            ap.error("Wrong output path")
        run_map(a)
        return
    names = {f.stem: digest(f) for f in (data_path()/"theory/ipt").glob("*.npz")}
    first = [CONTROL, SCREEN, CANDIDATE]
    selected = a.models or first+sorted(names.keys()-set(first))
    if len(names) != 86 or not set(selected) <= names.keys() or len(set(selected)) != len(selected):
        ap.error("Unexpected or repeated model")
    h, eta = LEVELS[a.level]
    prepare(a.out, hashes={k: names[k] for k in selected}, seed=1, retries=[1001, 1002],
            extra=[2000, 2001], grid=[0., 3.8, a.step], T=a.temperature, level=a.level,
            step=h, eta=eta, solver=a.solver, reverse=a.reverse, sample_len=6)
    here = json.loads((a.out/"run.json").read_text())
    if a.reuse:
        prior = json.loads((a.reuse/"run.json").read_text())
        if not (here["settings"] == prior["settings"] and here["uv_lock"] == prior["uv_lock"] and
                all(v == prior["source"].get(k) for k, v in here["source"].items()
                    if k.startswith(("external/tbg-ipt/src/", "src/ipt_gpu/", "src/cascade_science/thf_reference",
                                     "scripts/simulate_gpu", "scripts/science_ipt_device_runs",
                                     "scripts/science_ipt_replay", "scripts/science_ipt_cuda_atlas",
                                     "scripts/science_ipt_sampling", "scripts/science_ipt_runs")))):
            raise ValueError("Can only reuse an identical sweep")
    rows, summary = [], []
    for i, name in enumerate(selected, 1):
        target = (a.out/name).resolve()
        if a.reuse and (a.reuse/name/"status.json").is_file():
            target = (a.reuse/name).resolve()
        else:
            target.mkdir()
            env = model_env(name, target)
            cmd = [sys.executable, str(Path(__file__).resolve()), str(target), a.level, "--temperature",
                   str(a.temperature), "--step", str(a.step), "--solver", a.solver, "--single", name]
            if a.reverse:
                cmd.append("--reverse")
            with (target/"driver.log").open("x") as log:
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        status = json.loads((target/"status.json").read_text())
        if json.loads((target/"source.json").read_text()) != {name+".npz": names[name]}:
            raise ValueError("Unexpected source")
        if status["saved"]:
            if (digest(target/"states.npz") != status["saved"] or
                    digest(target/"replay.csv") != status["replay"]):
                raise ValueError("Changed sweep result")
            batch = read(target/"replay.csv")
        else:
            batch = []
        if len(batch)+len(status["failures"]) != round(3.8/a.step)+1:
            raise ArithmeticError("Incomplete run")
        rows.extend(batch)
        passed = sum(r["verified"] == "True" for r in batch)
        summary.append(dict(model=name, saved=len(batch), verified=passed, seconds=status["seconds"],
                            code=status["code"], failed=len(status["failures"]), source=str(target),
                            sha=digest(target/"status.json")))
        print(f"{i}/{len(selected)}", name, len(batch), passed, round(status["seconds"], 1), flush=True)
    write_csv(a.out/"timings.csv", summary)
    if rows:
        write_csv(a.out/"replay.csv", rows)


if __name__ == "__main__":
    main()
