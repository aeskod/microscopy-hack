"""Construct CT-DMFT initialization files from distinct, independently replayed IPT roots."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json

import numpy as np

from cascade_science.thf_reference import Problem, State
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_nested import BETA, evaluate
from science_ipt_runs import CONTROL, digest, json_dump, prepare
from science_ipt_weights import write_csv

MODELS = {"A": "th1.02_xi10_eps6", "B": "th1.00_xi10_eps7", "C": "th1.00_xi10_eps10",
          "D": "th1.08_xi10_eps4", "R": CONTROL}
CENTRAL = 2.9


def prepare_axis(root, out, name, targets, branch, level):
    source = root/"nested"/name
    files = {str(f): digest(f) for f in (source/"steps.csv", source/"states.npz",
                                          root/"nested"/"run.json")}
    settings = json.loads((root/"nested"/"run.json").read_text())["settings"]
    size, length = settings["levels"][level]
    if length != 6 or size not in (512, 1024):
        raise ValueError("Use the original L=6 mesh")
    p, lat, sha = configuration(name, length, root/"qmc")
    if any(settings["source_hashes"][k] != v for k, v in sha.items()):
        raise ValueError("Inconsistent input snapshot")
    q = Problem(p, lat, BETA, size, 1.)
    rows = [r for r in read(source/"steps.csv") if int(r["level"]) == level]
    with np.load(source/"states.npz", allow_pickle=False) as z:
        sigmas = z[str(level)]
    keep, proofs, rejected = [], [], []
    prepare(out, inputs=files, source_sha256=sha, parameters=asdict(p), model=name,
            length=length, gamma=1., size=size, beta=BETA, temperature=11.6,
            convention="bare", targets=targets, branch=branch, seed=None)
    for nu in targets:
        available = sorted([r for r in rows if float(r["nu"]) == nu], key=lambda v: float(v["mu"]))
        if not available or nu == CENTRAL and len(available) < 2:
            raise ValueError(f"Not enough roots at {nu} ({name})")
        if nu == CENTRAL:
            r = available[-1] if branch == "high" else available[0]
            if float(available[-1]["mu"])-float(available[0]["mu"]) < 1.:
                raise ValueError("Indistinguishable branches")
        else:
            r = min(available, key=lambda v: int(v["start"]))
        i = int(r["index"])
        st = State(nu-float(r["shift"])/p.w, float(r["mu_c"]), float(r["mt"]), sigmas[i])
        row, proof, _ = evaluate(q, nu, st)
        if (abs(row["mu"]-float(r["mu"])) > 1.e-7 or abs(row["margin"]-float(r["margin"])) > 1.e-8
                or r["model"] != name):
            raise ArithmeticError("Failed independent root replay")
        keep.append(dict(**row, source=r["src"], index=i, start=r["start"]))
        proofs.append(dict(nu=nu, **proof))
        rejected.extend(dict(nu=nu, mu=float(v["mu"]), origin=v["src"], index=int(v["index"]))
                        for v in available if v != r)
        np.savez_compressed(out/f"nu_{nu:+.4f}.npz", z=q.grid.z, **vars(st))
    write_csv(out/"axis.csv", keep)
    write_csv(out/"witnesses.csv", proofs)
    json_dump(out/"other_seeds.json", rejected)
    json_dump(out/"digest.json", {p.name: digest(p) for p in sorted(out.iterdir())})
    print(name, branch, [(r["nu"], round(r["mu_c"], 4)) for r in keep], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    ap.add_argument("--level", choices=[0, 1], type=int, default=0)
    args = ap.parse_args()
    prepare(args.out, level=args.level, models=MODELS, selected=args.models, seed=None)
    for code in args.models:
        for branch in ("low", "high"):
            targets = [CENTRAL] if branch == "high" else [CENTRAL, 2.8, 3., 2.7, 3.1]
            prepare_axis(args.root, args.out/(code+"_"+branch), MODELS[code],
                         targets, branch, args.level)


if __name__ == "__main__":
    main()
