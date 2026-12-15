"""Compare mixing schemes on the control map, with an optional paired CUDA run."""
import argparse
import csv
import os
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .gpu_validate_starts import MAP, ROOT, compare, extracted, official_slice
else:
    from gpu_validate_starts import MAP, ROOT, compare, extracted, official_slice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    data = Path(os.getenv("CASCADE_HUNTERS_DATA", ROOT / "data/cascade-hunters"))
    with np.load(data / "theory/ipt" / f"{MAP}.npz") as src:
        targets = (.9, 1.7, 1.8, 1.9)
        refs = {n: official_slice(src, n) for n in targets}
        params = str(src["params_json"])
        temperature = float(src["T_K"])

    # thf reads the model once, at import time.
    if any(key in os.environ for key in ("IPT_U", "IPT_U2", "IPT_T0")):
        parser.error("Unset IPT_U, IPT_U2 and IPT_T0 to reproduce the control map")
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "params.json"
    path.write_text(params)
    os.environ.update(IPT_TERMS="lmf", IPT_PARAMS=str(path), IPT_BACKEND="numba")
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external/tbg-ipt/src")]
    import dmft_ipt
    import ipt_adaptive

    solvers = [("random", dmft_ipt.solve, dict(mix=-1, rng_seed=2002)),
               ("adaptive", ipt_adaptive.solve, {})]
    if args.cuda:
        from ipt_gpu import GpuLattice
        solvers.append(("cuda", ipt_adaptive.solve, dict(lattice=GpuLattice)))

    seeds = {}
    cases = [(n, None) for n in targets] + [(1.8, 1.7), (1.8, 1.9)]
    with (args.out / "summary.csv").open("x", newline="") as stream:
        writer = None
        for nu, neighbor in cases:
            if neighbor is not None and neighbor not in seeds:
                print(f"Skipping start from {neighbor}, no validated CPU seed", file=sys.stderr)
                continue
            start = neighbor if neighbor is not None else "cold"
            for name, solve, options in solvers:
                result = solve(nu, T=temperature, seed=seeds.get(neighbor), verbose=False,
                               amix=(.03, .15), maxit=200, **options)
                dest = args.out / f"{name}_{nu}_from_{start}.npz"
                np.savez(dest, **result)
                # Upstream reports residuals BEFORE its update, i.e. at our saved state.
                probe = dmft_ipt.solve(nu, T=temperature, seed=dest, maxit=1, verbose=False)
                ds, dd, filling = probe["hist"][0, 7:]
                verified = bool(result["converged"] and ds < .005 and dd < .0005
                                and abs(filling - nu) < 1e-4)
                spectra = extracted(result)
                if name == "adaptive":
                    cpu = spectra
                    if verified and neighbor is None:
                        seeds[nu] = dest
                ref = compare(spectra, refs[nu])
                paired = compare(spectra, cpu) if name == "cuda" else {}
                row = dict(nu=nu, start=start, method=name, iterations=len(result["hist"]),
                           converged=result["converged"], verified=verified, dsig=ds, ddm=dd,
                           filling_error=abs(filling - nu), A_f=ref["A_f_rel_l2"], A_c=ref["A_c_rel_l2"],
                           vs_cpu_f=paired.get("A_f_rel_l2"), vs_cpu_c=paired.get("A_c_rel_l2"))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(dest.name, row["iterations"], verified, flush=True)


if __name__ == "__main__":
    main()
