"""Generate independent, unmodified CPU / CUDA runs with a recorded input manifest."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "external/tbg-ipt/src"
CONTROL = "th1.06_xi10_eps6"
SECOND = "th1.04_w0.9_xi10_eps4"
SCREEN = "th1.06_xi10_eps10"
CANDIDATE = "th1.08_w0.7_xi10_eps10"
KB = .08617333262
DATA_ID = "ef23a5e19f3c90fa8114f0d4e3abea8d5b35e693"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def data_path():
    path = Path(os.environ["CASCADE_HUNTERS_DATA"])
    if not path.is_absolute() or not path.is_dir():
        raise ValueError("Set CASCADE_HUNTERS_DATA to the absolute path of the snapshot")
    return path


def json_dump(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")


def prepare(out, **settings):
    if out.resolve().is_relative_to(data_path().resolve()):
        raise ValueError("Results must be outside the input data")
    out.mkdir(parents=True, exist_ok=False)
    sources = [p for base in [ROOT / "src", ORIGINAL, ROOT / "scripts"]
               for p in base.rglob("*") if p.suffix in (".py", ".cu", ".cpp")]
    revision = os.getenv("STUDY_REVISION")
    if not revision:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), cpu)
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                       "--format=csv,noheader"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        gpu = None
    json_dump(out / "run.json", dict(command=sys.argv, revision=revision, data=DATA_ID,
              platform=platform.platform(), cpu=cpu, gpu=gpu, python=platform.python_version(),
              numpy=np.__version__, scipy=scipy.__version__, uv_lock=digest(ROOT / "uv.lock"),
              source={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(sources)},
              settings=settings))


def model_env(model, out):
    env = {k: v for k, v in os.environ.items() if not k.startswith("IPT_")}
    env.update(IPT_TERMS="lmf", IPT_T0="0", IPT_NPROC="8", IPT_BACKEND="numba",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    if model != "rai":
        source = data_path() / "theory/ipt" / (model + ".npz")
        with np.load(source, allow_pickle=False) as archive:
            if "mean field lmf" not in str(archive["solver"]) or float(archive["T_K"]) != 11.6:
                raise ValueError("Unexpected model or temperature")
            params = str(archive["params_json"])
        key = out / "params.json"
        with key.open("x", encoding="utf-8") as f:
            f.write(params)
        env["IPT_PARAMS"] = str(key.resolve())
        json_dump(out / "source.json", {source.name: digest(source)})
    return env


def run(out, model, engines, sample_len, beta, dw, width, eta):
    # The default THF constants in the pinned source apply to the Rai benchmark.
    temp = 1 / (KB * beta) if beta else 11.6
    prepare(out, model=model, T=temp, sample_len=sample_len, dw=dw, width=width, eta=eta,
            streams=[1, 1001, 1002, 2000, 2001], ipt_nproc=8)
    env = model_env(model, out)
    common = ["--start", "0", "--stop", "3.8", "--step", "0.1", "--maxit", "200",
              "--sample_len", str(sample_len), "--T", str(temp), "--dw", str(dw),
              "--wmax", str(width), "--eta", str(eta)]
    for engine in engines:
        folder = out / engine
        if engine == "cpu":
            commands = [[str(ORIGINAL / "sweep.py"), "--dir", str(folder), *common],
                        [str(ORIGINAL / "fill.py"), str(folder)]]
        else:
            flags = [] if engine == "fp64" else ["--" + engine]
            commands = [["scripts/simulate_gpu.py", "sweep", *flags, "--fill",
                         "--dir", str(folder), *common]]
        with (out / f"{engine}.log").open("x") as log:
            for cmd in commands:
                print("Running", engine, *cmd, flush=True)
                result = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
                print("exit", result.returncode, file=log, flush=True)
                if result.returncode and (engine == "cpu" or result.returncode != 1):
                    raise RuntimeError(f"Failed {cmd}, inspect {log.name}")
        paths = sorted(folder.glob("nu_*.npz"))
        if len(paths) != 39:
            raise RuntimeError(f"Incomplete sweep, inspect {log.name}")
        rows = {}
        for path in paths:
            with np.load(path, allow_pickle=False) as z:
                ok = bool(z["converged"]) and abs(float(z["nu"]) - float(path.stem[3:])) < 1e-4
                rows[path.name] = dict(ok=ok, iterations=len(z["hist"]), sha256=digest(path))
        json_dump(out / f"{engine}.json", rows)
        print(engine, sum(r["ok"] for r in rows.values()), "of", len(rows), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--model", choices=[CONTROL, SECOND, SCREEN, CANDIDATE, "rai"], default=CONTROL)
    p.add_argument("--engines", nargs="+", choices=["cpu", "fp64", "mixed", "accelerated"],
                   default=["fp64", "mixed", "accelerated", "cpu"])
    p.add_argument("--sample-len", type=int, default=6)
    p.add_argument("--beta", type=float)
    p.add_argument("--dw", type=float, default=.25)
    p.add_argument("--width", type=float, default=300.)
    p.add_argument("--eta", type=float, default=.25)
    a = p.parse_args()
    if (a.beta is not None and a.beta <= 0) or min(a.sample_len, a.dw, a.width, a.eta) <= 0:
        p.error("Positive scales required")
    run(a.out.resolve(), a.model, a.engines, a.sample_len, a.beta, a.dw, a.width, a.eta)


if __name__ == "__main__":
    main()
