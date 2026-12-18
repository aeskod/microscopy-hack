"""Independent pinned upstream sweeps. Preserve partial outputs and check every stored row."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from cascade_science.thf_reference import Lattice, Model
from science_ipt_ctcheck import read
from science_ipt_replay import evaluate
from science_ipt_runs import (CONTROL, ORIGINAL, ROOT, data_path, digest, json_dump,
                              model_env, prepare)
from science_ipt_weights import write_csv


def check(out, model):
    sys.path.insert(0, str(ORIGINAL))
    import dmft_ipt as cpu
    import numba
    with np.load(data_path()/"theory/ipt"/(model+".npz"), allow_pickle=False) as z:
        p = Model.from_params(json.loads(str(z["params_json"]))["thf"])
        ref = {round(x, 1): (a, c) for x, a, c in zip(z["nu"], z["A_f"], z["A_c"], strict=True)}
    if p.u != cpu.U or cpu.TERMS != {"lmf"} or numba.get_num_threads() != 8:
        raise ValueError("Inconsistent runtime parameters or partition of reciprocal space")
    cfg = dict(T=11.6, sample_len=6, eta=.25)
    lat = cpu.Lattice(*cpu.sample_BZ_direct(6), cpu.SBhamiltonian(), cpu.grid(300., .25),
                      1/(11.6*cpu.KB), 1.)
    independent = Lattice.build(p, 6)
    rows, failed, hashes = [], [], {}
    for nu in np.arange(41)/10:
        file = out/"cpu"/f"nu_{nu:+.2f}.npz"
        if not file.is_file():
            failed.append(dict(nu=nu, released=bool(nu in ref), error="No checkpoint"))
            continue
        hashes[file.name] = digest(file)
        with np.load(file, allow_pickle=False) as z:
            try:
                entry = evaluate(z, nu, p, cfg, lat, independent, ref)
            except (ValueError, ArithmeticError) as exc:
                if str(exc) == "Wrong grid or model":
                    raise
                failed.append(dict(nu=nu, released=bool(nu in ref), error=str(exc)))
                continue
            rows.append(dict(model=model, mode="cpu", released=nu in ref, **entry))
    json_dump(out/"status.json", dict(hashes=hashes, failures=failed, chunks=numba.get_num_threads()))
    write_csv(out/"replay.csv", rows)


def sweep(out, model):
    out.mkdir()
    env = model_env(model, out)
    # The upstream kernel partitions the k sum explicitly into 8 chunks. OpenMP
    # can execute those chunks serially, avoiding 8 waiting threads per process.
    env.update(NUMBA_THREADING_LAYER="omp", NUMBA_NUM_THREADS="8", OMP_THREAD_LIMIT="1",
               OMP_WAIT_POLICY="PASSIVE")
    commands = [[str(ORIGINAL/"sweep.py"), "--dir", str(out/"cpu"), "--start", "0",
                 "--stop", "4", "--step", ".1", "--maxit", "200", "--eta", ".25"],
                [str(ORIGINAL/"fill.py"), str(out/"cpu")],
                [str(Path(__file__).resolve()), str(out), "--check", model]]
    with (out/"cpu.log").open("x") as f:
        for command in commands:
            print(command, file=f, flush=True)
            subprocess.run([sys.executable, *command], env=env, cwd=ROOT, stdout=f,
                           stderr=subprocess.STDOUT, check=True)
    return read(out/"replay.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--check", help=argparse.SUPPRESS)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "TOTAL"), default=(0, 1))
    p.add_argument("--join", type=Path, nargs="+")
    a = p.parse_args()
    files = sorted((data_path()/"theory/ipt").glob("*.npz"), key=lambda x: (x.stem != CONTROL, x.name))
    index, total = a.shard
    if len(files) != 86 or not 0 <= index < total <= len(files) or not 1 <= a.workers <= 24:
        p.error("Expected 86 maps and valid worker/shard counts")
    if a.check:
        if a.check not in {f.stem for f in files}:
            p.error("Unknown input map")
        check(a.out, a.check)
        return
    if not a.join:
        files = files[index::total]
    hashes = {f.stem: digest(f) for f in files}
    prepare(a.out, hashes=hashes, workers=a.workers, parts=[str(f) for f in a.join or []],
            seed=1, retries=[1001, 1002], extra=[2000, 2001], grid=[0., 4., .1], chunks=8,
            omp_thread_limit=1)
    rows, problems = [], {}
    if a.join:
        parts = {}
        for path in a.join:
            run = json.loads((path/"run.json").read_text())
            if parts.keys() & run["settings"]["hashes"].keys():
                raise ValueError("Duplicate models")
            parts.update(run["settings"]["hashes"])
            fingerprint = json.loads((a.out/"run.json").read_text())
            if (run["uv_lock"] != fingerprint["uv_lock"] or any(
                    run["source"][k] != v for k, v in fingerprint["source"].items()
                    if k.startswith("external/tbg-ipt/src/") or k in
                    ("scripts/science_ipt_cpu_atlas.py", "scripts/science_ipt_replay.py",
                     "scripts/science_ipt_runs.py", "src/cascade_science/thf_reference.py"))):
                raise ValueError("Different solver or replay in "+str(path))
            for name in run["settings"]["hashes"]:
                folder = path/name
                s = json.loads((folder/"status.json").read_text())
                if any(digest(folder/"cpu"/k) != v for k, v in s["hashes"].items()):
                    raise ValueError("Changed checkpoint")
                problems[name] = s["failures"]
                rows.extend(read(folder/"replay.csv"))
        if parts != hashes:
            raise ValueError("Inputs or coverage differ")
    else:
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            jobs = {pool.submit(sweep, (a.out/name).resolve(), name): name for name in hashes}
            for job in as_completed(jobs):
                name, batch = jobs[job], job.result()
                rows.extend(batch)
                problems[name] = json.loads((a.out/name/"status.json").read_text())["failures"]
                print(name, len(batch), sum(r["verified"] == "True" for r in batch),
                      len(problems[name]), flush=True)
    rows.sort(key=lambda r: (r["model"], float(r["nu"])))
    write_csv(a.out/"replay.csv", rows)
    json_dump(a.out/"failures.json", problems)
    print(len(rows), "states recorded,", sum(r["released"] == "True" for r in rows), "published")


if __name__ == "__main__":
    main()
