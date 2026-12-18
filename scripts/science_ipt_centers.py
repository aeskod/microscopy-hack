"""Bind the moment witnesses to all original trajectories, with a second integer reduction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from cascade_science.charge_moments import hybrid_cap
from cascade_science.radial import Hexagon
from cascade_science.thf_reference import Lattice, Model
from science_ipt_ctcheck import read
from science_ipt_runs import CONTROL, KB, data_path, digest, prepare
from science_ipt_weights import write_csv

LAYOUT = [(512, 6), (1024, 6), (1024, 12), (1024, 24), (1024, 0), (2048, 0)]
TAGS = ("nested", "bridge", "continuum", "continuum_retry")


def quantize(g, s):
    """Return four integer columns. Keep them for an independent calculation of each sum."""
    centers = np.column_stack([g.real, g.imag, s.real, s.imag])
    centers = np.rint(np.ldexp(centers, [50, 50, 30, 30]))
    if not np.isfinite(centers).all() or np.max(abs(centers)) >= 2**62:
        raise ArithmeticError("Centers outside supported range")
    return centers.astype("<i8")


def reduce_prefix(c):
    n = len(c)
    if n not in (256, 512, 1024, 2048):
        raise ValueError("Unexpected grid")
    # Object arrays contain Python integers. Do not accumulate in an int64 array.
    gr, gi, sr, si = c.astype(object).T
    omega = np.arange(1, 2*n, 2, dtype=object)
    real = gr*sr-gi*si
    imag = gr*si+gi*sr
    u, v = abs(gr)+abs(gi), abs(sr)+abs(si)
    mass = sr*sr+si*si
    # Expand Re(S + S²G) independently of the complex product used for Re(SG).
    b = sr*(1 << 80)+(sr*sr-si*si)*gr-2*sr*si*gi
    return dict(size=n, occ=sum(gr), sg=sum(real), num=sum(b), zg=-(omega@gi), zsg=-(omega@imag),
                ga=sum(u), sa=sum(v), s2=sum(mass), grad=sum(abs((1 << 80)+2*real)+2*abs(imag)),
                wga=omega@u, wsa=omega@v, endpoints=c[[n//(1 << j)-1 for j in range(6)]].tolist())


def key(r, level):
    return (r["model"], float(r["nu"]), int(r["start"]), int(r.get("trial", -1)), level)


def index(records):
    result = {}
    for r in records:
        label = key(r, int(r["level"]))
        if label in result:
            raise ValueError("Duplicate identifier")
        result[label] = r
    return result


def witnesses(path):
    with path.open() as f:
        rows = list(map(json.loads, f))
    small = index(r for r in rows if r["data"]["size"] == 256)
    large = index(r for r in rows if r["data"]["size"] != 256)
    if small.keys() != large.keys():
        raise ValueError("Unpaired prefixes")
    return small, large


def entries(root, name):
    used = set()
    for tag in TAGS:
        shared = tag in ("bridge", "continuum_retry")
        base = root/tag if shared else root/tag/name
        rows = read(base/"steps.csv")
        with np.load(base/"states.npz", allow_pickle=False) as f:
            vectors = {k: f[k] for k in f.files}
        pool = {k for k in vectors} if shared else {(k, j) for k, v in vectors.items() for j in range(len(v))}
        for r in rows:
            size = int(r.get("size", r.get("freq")))
            level = int(r["level"]) if "level" in r else {1024: 4, 2048: 5}[size]
            if LAYOUT[level][0] != size or (level < 4 and int(r["length"]) != LAYOUT[level][1]):
                raise ValueError("Different computational grid")
            idx = r["index"] if shared else (str(level if level < 4 else size), int(r["index"]))
            if idx not in pool:
                raise ValueError("Reused or unknown array row")
            pool.remove(idx)
            if r["model"] != name:
                if not shared:
                    raise ValueError("Wrong model folder")
                continue
            k = key(r, level)
            if k in used:
                raise ValueError("Repeated trajectory")
            used.add(k)
            sigma = vectors[idx] if shared else vectors[idx[0]][idx[1]]
            if sigma.shape != (size,) or not np.all(sigma.imag < 0):
                raise ArithmeticError("Unexpected stored self-energy")
            yield tag, k, r, sigma
        if pool:
            raise ValueError("Unreferenced entries in original files")


def verify_witness(record, k, tag, stats, u, beta, mf, cap):
    if (key(record, int(record["level"])) != k or record["source"] != tag
            or Q(record["u"]) != Q(u) or Q(record["beta"]) != Q(beta)
            or Q(record["mf"]) != Q(mf) or record["cap"] != cap):
        raise ValueError("Mismatch in probe parameters")
    if stats != record["data"]:
        raise ValueError(f"Integer reduction failed, {k}, {stats['size']}")


def verify(job):
    root, out, name = job
    file = data_path()/"theory/ipt"/(name+".npz")
    with np.load(file, allow_pickle=False) as z:
        p = Model.from_params(json.loads(str(z["params_json"]))["thf"])
        beta = 1/(KB*float(z["T_K"]))
        targets = [float(round(float(v), 1)) for v in z["nu"]]
    if len(set(targets)) != len(targets) or beta != 1/(KB*11.6):
        raise ValueError("Incorrect published targets")
    main = witnesses(root/"moments"/name/"statistics.jsonl")
    small = witnesses(root/"prefix512"/name/"statistics.jsonl")
    if small[0] != main[0]:
        raise ValueError("Mismatched short centers")
    keys = set(main[0])
    if {k[1] for k in keys if k[-1] == 0} != set(targets):
        raise ValueError("Missing public target")
    sets = [{k[:-1] for k in keys if k[-1] == l} for l in range(6)]
    if (sets[0] != sets[1] or not sets[3] <= sets[2] <= sets[1] or sets[4] != sets[5]
            or {k[1] for k in sets[4]} != set(targets)):
        raise ValueError("Invalid grid sequence")
    direct = {k for k in sets[4] if k[-1] == -1}
    missing = sets[0]-direct
    retry = {k[:-1]+(-1,) for k in sets[4] if k[-1] >= 0}
    if not direct <= sets[0] or missing != retry:
        raise ValueError("Unaccounted restart")
    for tag, expected in (("bridge", sets[1]-sets[2]), ("radial", missing)):
        path = root/tag/("history.json" if tag == "bridge" else "failures.json")
        rows = json.loads(path.read_text())
        listed = {key(r, 0)[:-1] for r in rows if r["model"] == name and not r.get("completed", False)}
        if listed != expected:
            raise ValueError(f"Different missing states in {tag}")
    retry_rows = json.loads((root/"continuum_retry/history.json").read_text())
    attempts = {key(r, 0)[:-1] for r in retry_rows if r["model"] == name and r["result"] == "ok"}
    if attempts != sets[4]-direct:
        raise ValueError("Retry manifest mismatch")
    z = 1j*(np.arange(2048)+.5)*(2*np.pi/beta)
    lattices = {0: Hexagon(p, 640, False), **{n: Lattice.build(p, n) for n in (6, 12, 24)}}
    cap = hybrid_cap(p.theta, p.gamma, p.prime, p.lam)
    rows = []
    selected = {}
    for tag, k, r, s in entries(root, name):
        keys.remove(k)
        _, nu, start, trial, level = k
        size, length = LAYOUT[level]
        mf, mc, mu = (float(r[k]) for k in ("mu_f", "mu_c", "mu"))
        vf = float(r["vf"]) if level >= 4 else nu-float(r["shift"])/p.w
        if max(abs(mu-mf-p.w*(nu-vf)), abs(mu-mc-p.w*vf-p.v*(nu-vf))) > 1.e-7:
            raise ValueError("Changed chemical convention")
        q = lattices[length]
        f = z[:size]+mf-7*p.u*vf/8-s
        g, gc = q.green(f, z[:size]+mc+1j)
        if (abs(g[0]-complex(float(r["gf0_re"]), float(r["gf0_im"]))) > 1.e-10
                or np.max(g.imag) >= 0 or np.max(gc.imag) >= 0 or q.variance > cap):
            raise ArithmeticError("Invalid Green function or cap")
        centers = quantize(g, s)
        for m, table in [(256, main[0]), (512, small[1]), (size, main[1])]:
            values = reduce_prefix(centers[:m])
            verify_witness(table[k], k, tag, values, p.u, beta, mf, cap)
        rows.append(dict(model=name, nu=nu, level=level, start=start, trial=trial, source=tag,
                         size=size, index=r["index"], sigma_bytes=sha256(s.astype("<c16").tobytes()).hexdigest(),
                         full=sha256(centers.tobytes()).hexdigest(),
                         prefix=sha256(centers[:512].tobytes()).hexdigest()))
        if (name == CONTROL and nu in (0., 1.8, 2., 2.9, 3.3) or
                name == "th1.08_w0.7_xi10_eps10" and nu in (.1, .3, .7)):
            selected[f"{level}_{int(round(10*nu))}_{start}_{trial}"] = centers
    if keys:
        raise ValueError("No matching upstream trajectory")
    if selected:
        np.savez_compressed(out/(name+".npz"), **selected)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--models", nargs="+")
    args = ap.parse_args()
    files = sorted((data_path()/"theory/ipt").glob("*.npz"))
    root = args.root
    base = json.loads((root/"moments/run.json").read_text())["settings"]
    pref = json.loads((root/"prefix512/run.json").read_text())["settings"]
    if (len(files) != 86 or {f.stem for f in files} != set(base["models"])
            or pref["inputs"] != base["inputs"] or pref["fixed_size"] != 512):
        raise ValueError("Incompatible input inventories")
    if any(digest(f) != base["source_hashes"][f.name] for f in files):
        raise ValueError("Changed model archive")
    names = args.models or sorted(base["models"], key=lambda t: (t != CONTROL, t))
    if not 1 <= args.workers <= 8 or not set(names) <= set(base["models"]) or len(set(names)) != len(names):
        raise ValueError("Invalid list of models or workers")
    paths = [root/k/name/"statistics.jsonl" for name in names for k in ("moments", "prefix512")]
    paths.extend(root/t for t in ("bridge/history.json", "radial/failures.json", "continuum_retry/history.json"))
    inputs = {str(f): digest(f) for f in paths}
    for f, expected in base["inputs"].items():
        if digest(Path(f)) != expected:
            raise ArithmeticError("Changed trajectory files")
        inputs[f] = expected
    prepare(args.out, inputs=inputs, models=names, hashes=base["source_hashes"], workers=args.workers, rng=None)
    jobs = [(root, args.out, name) for name in names]
    catalog = []
    with ProcessPoolExecutor(args.workers) as pool:
        for name, rows in zip(names, pool.map(verify, jobs), strict=True):
            print(name, len(rows), flush=True)
            catalog.extend(rows)
    write_csv(args.out/"bindings.csv", catalog)
    by_level = []
    for l in range(6):
        rows = [r for r in catalog if r["level"] == l]
        by_level.append(dict(level=l, trajectories=len(rows), keys=len({(r["model"], r["nu"]) for r in rows}),
                             centers=sum(r["size"] for r in rows)))
    write_csv(args.out/"counts.csv", by_level)
    print(len(catalog), sum(r["centers"] for r in by_level), flush=True)


if __name__ == "__main__":
    main()
