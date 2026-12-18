"""Independent FP64 replay of the published nodes, one fresh process per model."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import cascade_hunters as ch
import gpu_validate_grid as gv


def solve(row, out):
    start = perf_counter()
    name = row["name"]
    path = Path(os.environ["CASCADE_HUNTERS_DATA"]) / "theory/ipt" / (name + ".npz")
    ref, targets, args = gv.load_map(path)
    if len(targets) != row["n_points"] or args.T != row["T_K"]:
        raise ValueError(name)
    for key in list(os.environ):
        if key.startswith("IPT_"):
            del os.environ[key]
    params = out / (name + ".params")
    params.write_text(str(ref["params_json"]))
    os.environ.update(IPT_PARAMS=str(params.resolve()), IPT_TERMS="lmf")
    import cupy as cp
    import thf
    from ipt import grid

    device = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    if ("A100" not in device or thf.PARAMS_JSON != params.read_text() or thf.T0
            or thf.TERMS != {"lmf"} or not np.array_equal(grid(args.wmax, args.dw), ref["w"])):
        raise ValueError("Unexpected device, THF configuration or grid")
    points, trace = gv.sweep("fp64", targets, args)
    diagnostics, spectra, nodes = [], [], []
    for i, t in enumerate(targets):
        point = points[t]
        info = dict(target=t, log=trace[t], **gv.diagnostic(point, t))
        if info["ok"]:
            if not np.array_equal(point["w"], ref["w"]) or point["Gloc"].dtype != np.complex128:
                raise ValueError("Invalid grid or precision")
            obs = gv.observables(point)
            info.update(gv.distance({k: ref[k][i] for k in obs}, obs))
            nodes.append(t)
            spectra.append(obs)
        diagnostics.append(info)
    np.savez(out / (name + ".npz"), w=ref["w"], targets=nodes,
             **{k: np.asarray([s[k] for s in spectra]) for k in ("A_f", "A_c", "mu", "n_f", "nu")})
    meta = dict(name=name, mode="fp64", sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                args=vars(args), solver=str(ref["solver"]), device=device, cupy=cp.__version__,
                runtime=cp.cuda.runtime.runtimeGetVersion(), numpy=np.__version__, python=sys.version,
                points=diagnostics, seconds=perf_counter()-start)
    (out / (name + ".json")).write_text(json.dumps(meta, allow_nan=False))
    print(name, len(nodes), "/", len(targets), meta["seconds"], flush=True)


def main(out):
    rows = ch.theory_index()
    if len(rows) != 86 or len({r["name"] for r in rows}) != 86 or sum(r["n_points"] for r in rows) != 3444:
        raise ValueError("Wrong index")
    if len(sys.argv) == 3:
        solve(rows[int(sys.argv[2])], out)
        return
    out.mkdir(parents=True)
    start = perf_counter()
    elapsed = []
    for i in range(len(rows)):
        t = perf_counter()
        subprocess.run([sys.executable, __file__, str(out), str(i)], check=True)
        elapsed.append(perf_counter()-t)
    (out.parent / "physics.json").write_text(json.dumps(dict(seconds=perf_counter()-start, maps_s=elapsed)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
