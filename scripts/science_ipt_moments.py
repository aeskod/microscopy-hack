"""Reconstruct third-occupation and first-self-energy witnesses across all reported grids."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np

from cascade_science.charge_moments import Incompatible, certify, hybrid_cap, statistics
from cascade_science.ipt_box import SCALE
from cascade_science.ipt_reference import Matsubara
from cascade_science.radial import Hexagon
from cascade_science.thf_reference import Lattice
from science_ipt_axis import configuration
from science_ipt_ctcheck import read
from science_ipt_nested import BETA, LEVELS
from science_ipt_runs import CONTROL, digest, prepare, json_dump
from science_ipt_weights import write_csv


# Radii are on complex values, mu tolerance refers to the local potential.
RULES = {
    "wide": ("1e-6", ".01", ".01"),
    "sharp": ("1e-9", "1e-5", ".01"),
    "coarser": ("1e-8", "1e-4", ".01"),
    "tight": ("1e-10", "1e-6", ".01"),
}
Q12 = 10**12
ID = ("model", "nu", "level", "start", "trial", "source")


def upper(v):
    return -((-v*Q12)//SCALE)


def lower(v):
    return v*Q12//SCALE


def assess(w, rule):
    """Depend only on dyadic sufficient statistics and rational inputs."""
    eg, es, em = RULES[rule]
    labels = {k: w[k] for k in ID}
    labels.update(rule=rule, size=w["data"]["size"], original_pair=w["pair"])
    fields = ("n", "t", "mass", "r", "D", "triple", "required", "measured", "difference")
    result = dict(**labels, reason="", facet="", facet_upper=None, facet_excluded=False, band_excluded=False,
                  excluded=False, **{k+"_"+side: None for k in fields for side in ("lo", "hi")})
    try:
        v = certify(w["data"], w["beta"], w["u"], eg, es, mu_f=w["mf"], emu=em, variance=w["cap"])
    except Incompatible as exc:
        result.update(reason=str(exc), excluded=True)
        return result
    endpoint, facet = min((v[k].b, k) for k in v if k.startswith(("P", "H")))
    band = v["difference"]
    result.update(facet=facet, facet_upper=upper(endpoint), facet_excluded=endpoint < 0,
                  band_excluded=band.a > 0 or band.b < 0,
                  excluded=endpoint < 0 or band.a > 0 or band.b < 0)
    for k in fields:
        result[k+"_lo"] = lower(v[k].a)
        result[k+"_hi"] = upper(v[k].b)
    return result


def read_group(folder, name):
    for r in read(folder/"steps.csv"):
        if r["model"] == name:
            yield r


def states(root, name, retry):
    # Return all trajectories including coalescence. Keep restarts separate.
    for tag in ["nested", "continuum", "bridge", "continuum_retry"]:
        if tag == "continuum_retry" and not retry:
            continue
        extra = tag in ("bridge", "continuum_retry")
        folder = root/tag if extra else root/tag/name
        with np.load(folder/"states.npz", allow_pickle=False) as f:
            matrix = {} if extra else {k: f[k] for k in f.files}
            for r in read_group(folder, name):
                if tag in ("nested", "bridge"):
                    level = int(r["level"])
                    size, length = LEVELS[level]
                    idx = str(level)
                else:
                    size, length = int(r["size"]), 0
                    level, idx = {1024: 4, 2048: 5}[size], str(size)
                sigma = f[r["index"]] if extra else matrix[idx][int(r["index"])]
                if sigma.shape != (size,) or np.max(sigma.imag) > 0 or not np.isfinite(sigma).all():
                    raise ValueError("Unexpected self-energy")
                yield tag, level, length, r, sigma


def model(job):
    root, out, name, retry, fixed_size = job
    p, lattice, _ = configuration(name, 6, root/"qmc")
    lat = {6: lattice, 12: Lattice.build(p, 12), 24: Lattice.build(p, 24), 0: Hexagon(p, 640, False)}
    cap = hybrid_cap(p.theta, p.gamma, p.prime, p.lam)
    if max(x.variance for x in lat.values()) > cap:
        raise ArithmeticError("Invalid variance cap")
    meshes = {n: Matsubara(BETA, n) for n in (512, 1024, 2048)}
    saved, verification, checks = [], [], []
    previous, seen = {}, set()
    for src, level, length, row, s in states(root, name, retry):
        nu, start, trial = float(row["nu"]), int(row["start"]), int(row.get("trial", -1))
        n = len(s)
        mf, mc = float(row["mu_f"]), float(row["mu_c"])
        vf = float(row["vf"]) if "vf" in row else nu-float(row["shift"])/p.w
        z = meshes[n].z
        g = lat[length].green(z+mf-7*p.u*vf/8-s, z+mc+1j)[0]
        if (abs(g[0]-complex(float(row["gf0_re"]), float(row["gf0_im"]))) > 1.e-10
                or abs(s[0]-complex(float(row["sigma0_re"]), float(row["sigma0_im"]))) > 1.e-10
                or max(float(row["ds"]), 40*float(row["dvf"])) > 3.e-7):
            raise ArithmeticError("State does not reproduce")
        if (nu, start, trial, level) in seen:
            raise ArithmeticError("Ambiguous source")
        seen.add((nu, start, trial, level))
        labels = dict(model=name, nu=nu, level=level, start=start, trial=trial, source=src)
        key = nu, start, trial
        if level in (1, 5):
            old, sig, m = previous[key]
            checks.append(dict(**labels, count=len(old), dg=max(abs(g[:len(old)]-old)),
                               ds=max(abs(s[:len(old)]-sig)), dmf=abs(mf-m)))
        if level in (0, 4):
            previous[key] = g, s, mf
        for limit in (256, fixed_size or n):
            witness = dict(**labels, beta=str(Q(BETA)), u=str(Q(p.u)), mf=str(Q(mf)), cap=cap,
                           pair=row["excluded"] == "True", data=statistics(g[:limit], s[:limit]))
            if limit == 256:
                rules = ["wide"]
            elif fixed_size:
                rules = ["coarser"]
            elif level in (0, 5):
                rules = ["sharp", "coarser", "tight"]
            else:
                rules = ["sharp"]
            for rule in rules:
                verification.append(assess(witness, rule))
            saved.append(dict(**witness, rules=rules))
    dst = out/name
    dst.mkdir()
    with (dst/"statistics.jsonl").open("x") as stream:
        for w in saved:
            print(json.dumps(w, separators=(",", ":"), allow_nan=False), file=stream)
    write_csv(dst/"checks.csv", checks)
    write_csv(dst/"results.csv", verification)
    return name, len(saved), len(verification), sum(r["excluded"] for r in verification)


def replay(folder):
    with (folder/"statistics.jsonl").open() as stream:
        actual = []
        for line in stream:
            w = json.loads(line)
            for rule in w["rules"]:
                r = assess(w, rule)
                actual.append({k: "" if v is None else str(v) for k, v in r.items()})
    if actual != read(folder/"results.csv"):
        raise ArithmeticError(f"Replay failed for {folder.name}")
    return folder.name, len(actual)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip-retries", action="store_true")
    ap.add_argument("--prefix", type=int, choices=(320, 384, 448, 512),
                    help="Use a common prefix of every source grid, in addition to 256")
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    if a.workers < 1 or a.workers > 16:
        ap.error("Choose 1-16 CPU workers")
    if a.replay:
        cfg = json.loads((a.out/"run.json").read_text())["settings"]
        if cfg["rules"] != {k: list(v) for k, v in RULES.items()}:
            raise ValueError("Changed rules")
        with ProcessPoolExecutor(a.workers) as pool:
            for record in pool.map(replay, [a.out/m for m in cfg["models"]]):
                print(*record, flush=True)
        return
    config = json.loads((a.root/"continuum/run.json").read_text())["settings"]
    names = a.models or sorted(config["models"], key=lambda k: (k != CONTROL, k))
    if (len(set(names)) != len(names) or set(names)-set(config["models"])
            or config["orders"] != [320, 640] or config["sizes"] != [1024, 2048]):
        raise ValueError("Invalid model list or grids")
    folders = [a.root/"bridge"]+([] if a.skip_retries else [a.root/"continuum_retry"])
    src = json.loads((a.root/"radial/run.json").read_text())["settings"]["source_hashes"]
    for name in names:
        folders.extend(a.root/m/name for m in ("nested", "continuum"))
        _, _, hashes = configuration(name, 6, a.root/"qmc")
        if any(src.get(k) != v for k, v in hashes.items()):
            raise ValueError("Changed model parameters")
    inputs = {str(p): digest(p) for folder in folders for p in [folder/"steps.csv", folder/"states.npz"]}
    prepare(a.out, inputs=inputs, rules=RULES, models=names, intervals="q12", rng=None, workers=a.workers,
            fixed_size=a.prefix,
            skip_retries=a.skip_retries, source_hashes=src)
    jobs = [(a.root, a.out, name, not a.skip_retries, a.prefix) for name in names]
    with ProcessPoolExecutor(a.workers) as pool:
        for record in pool.map(model, jobs):
            print(*record, flush=True)


if __name__ == "__main__":
    main()
