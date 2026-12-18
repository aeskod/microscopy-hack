"""Refine one axis at a time, using the pinned solver or a serial kernel replay."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/tbg-ipt/src"))
CASES = {
    "base": (6, 300, .25, .25), "coarse": (6, 300, .5, .25),
    "fine": (6, 300, .125, .25), "k4": (4, 300, .25, .25),
    "k8": (8, 300, .25, .25), "wide": (6, 450, .25, .25),
    "eta": (6, 300, .25, .125),
}


def run(out, backend, branches):
    out.mkdir(parents=True, exist_ok=False)
    src = Path(os.environ["CASCADE_HUNTERS_DATA"]) / "theory/ipt/th1.06_xi10_eps6.npz"
    params = out / "params.json"
    params.write_text(str(np.load(src)["params_json"]))
    for key in list(os.environ):
        if key.startswith("IPT_"):
            del os.environ[key]
    os.environ.update(IPT_TERMS="lmf", IPT_NPROC="4", IPT_PARAMS=str(params))
    import dmft_ipt
    solve = dmft_ipt.solve
    if backend == "serial":
        from science_ipt_serial import build
        solve = build()
    meta = dict(command=sys.argv, platform=platform.platform(), python=sys.version,
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                data_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), cases=CASES)
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    for branch in branches:
        nu = 0. if branch == "neutral" else 1.8
        seed = None
        if branch != "neutral":
            seed = ROOT / "outputs" / {"left": "perf40/cpu-grid-01", "middle": "next/scan/resident_01",
                                       "right": "perf40/full"}[branch] / "nu_+1.80.npz"
            initial = np.load(seed)
            assert str(initial["params_json"]) == params.read_text()
            print(branch, seed, hashlib.sha256(seed.read_bytes()).hexdigest(), flush=True)
        for name, (nk, width, dw, eta) in CASES.items():
            path = out / f"{branch}_{name}.npz"
            start = seed
            if seed and (width != 300 or dw != .25):
                w = dmft_ipt.grid(width, dw)
                start = path.with_suffix(".seed.npz")
                sig = np.interp(w, initial["w"], initial["sig"])
                outside = abs(w) > 300
                sig[outside] *= 300 / abs(w[outside])
                np.savez(start, w=w, sig=sig, dm=initial["dm"], mu=initial["mu"])
            try:
                r = solve(nu, T=11.6, sample_len=nk, wmax=width, dw=dw, eta=eta,
                          mix=-1, amix=(.05, .2), maxit=180, tol_sig=.0005, tol_dm=.00005,
                          seed=start, verbose=False, rng_seed=2002)
            except (ValueError, FloatingPointError, ZeroDivisionError) as exc:
                print(path, exc, flush=True)
                path.with_suffix(".error.txt").write_text(str(exc))
                continue
            np.savez_compressed(path, **r)
            print(path, r["converged"], len(r["hist"]), r["hist"][-1, 7:9],
                  r["nu"], r["mu"], np.trapezoid(-r["Gf"].imag/np.pi, r["w"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--backend", choices=["original", "serial"], default="original")
    parser.add_argument("--branches", nargs="+", choices=["neutral", "left", "middle", "right"],
                        default=["neutral"])
    args = parser.parse_args()
    run(args.out, args.backend, args.branches)
