"""Bind the six grid catalogs to raw dyadic centers and export offline witnesses."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from cascade_science.radial import Hexagon
from cascade_science.thf_reference import Lattice
from science_ipt_axis import configuration
from science_ipt_centers import LAYOUT, entries, index, quantize, reduce_prefix, witnesses
from science_ipt_check_evidence import MATERIAL, PUBLIC_KEYS, TRAJECTORIES, inventory
from science_ipt_ctcheck import read
from science_ipt_nested import BETA
from science_ipt_runs import data_path, digest, json_dump, prepare
from science_ipt_strength import RADII
from science_ipt_weights import write_csv

METHODS = ("facet", "first", "second", "chain", "current")


def write_record(stream, info, buf):
    header = json.dumps(info, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")+b"\n"
    if len(header) > 4096 or len(buf) != 16384:
        raise ValueError("Oversized header or wrong center count")
    stream.write(header)
    stream.write(buf)


def lines(root, name, bindings):
    p = configuration(name, 6, root/"qmc")[0]
    lats = {n: Lattice.build(p, n) for n in (6, 12, 24)}
    lats[0] = Hexagon(p, 640, False)
    source = witnesses(root/"prefix512"/name/"statistics.jsonl")[1]
    proofs = index(read(root/"strong"/name/"proof.csv"))
    if set(proofs) != set(source):
        raise ArithmeticError("Different proof and frequency catalogs")
    par = {k: str(Q(getattr(p, k))) for k in ("theta", "gamma", "prime", "lam", "u")}
    z = 1j*(np.arange(512)+.5)*(2*np.pi/BETA)
    for tag, key, r, s in entries(root, name):
        _, nu, start, trial, level = key
        size, length = LAYOUT[level]
        w, pr, binding = source.pop(key), proofs.pop(key), bindings.pop(key)
        if (any(v["source"] != tag for v in (w, pr, binding)) or int(binding["size"]) != size or
                pr["excluded"] != "True" or pr["method"] not in METHODS or pr["rule"] != "coarser"
                or int(pr["size"]) != 512 or int(pr["value"]) <= 0 or pr["model"] != name):
            raise ArithmeticError("Unverified or conflicting record")
        mf, mc = float(r["mu_f"]), float(r["mu_c"])
        if Q(w["u"]) != Q(p.u) or Q(w["mf"]) != Q(mf) or Q(w["beta"]) != Q(BETA):
            raise ArithmeticError("Wrong energy scale")
        vf = float(r["vf"]) if level >= 4 else nu-float(r["shift"])/p.w
        gf = lats[length].green(z+mf-7*p.u*vf/8-s[:512], z+mc+1j)[0]
        c = quantize(gf, s[:512])
        buf = c.tobytes()
        if (reduce_prefix(c) != w["data"] or hashlib.sha256(buf).hexdigest() != binding["prefix"]
                or hashlib.sha256(s.astype("<c16").tobytes()).hexdigest() != binding["sigma_bytes"]):
            raise ArithmeticError("Incorrect trajectory or frequency reduction")
        info = dict(model=name, nu10=round(10*nu), start=start, trial=trial, level=level, source=tag,
                    **par, beta=w["beta"], mf=w["mf"], cap=w["cap"], method=pr["method"],
                    witness=pr["witness"], prefix=binding["prefix"])
        yield info, buf, int(pr["value"])
    if source or proofs:
        raise ArithmeticError("Not all proofs were used")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--models", nargs="+")
    a = ap.parse_args()
    center, strong = [json.loads((a.root/t/"run.json").read_text())["settings"] for t in ("centers", "strong")]
    if (set(center["models"]) != set(strong["models"]) or len(center["models"]) != 86
            or strong["radii"]["coarser"] != ["1e-8", "1e-4", ".01"]
            or strong["radii"] != RADII or strong["tests"] != ["coarser"]):
        ap.error("Choose the complete six-grid study")
    models = sorted(a.models or center["models"])
    if len(set(models)) != len(models) or not set(models) <= set(center["models"]):
        ap.error("Invalid models")
    path = a.root/"centers/bindings.csv"
    census = read(path)
    bindings = index(r for r in census if r["model"] in models)
    trajectories = [(r["model"], round(float(r["nu"])*10), int(r["level"]), int(r["start"]),
                     int(r["trial"]), r["source"]) for r in census]
    public = []
    for model in center["models"]:
        p, _, hashes = configuration(model, 6, a.root/"qmc")
        file = model+".npz"
        if hashes[file] != center["hashes"][file]:
            raise ArithmeticError("Unexpected model file")
        with np.load(data_path()/"theory/ipt"/file, allow_pickle=False) as f:
            public.extend((model, round(float(v)*10), *(str(Q(getattr(p, k))) for k in MATERIAL))
                          for v in f["nu"])
    if inventory(public) != PUBLIC_KEYS or inventory(trajectories) != TRAJECTORIES:
        raise ArithmeticError("Unexpected model or trajectory inventory")
    inputs = {str(path): digest(path)}
    for name in models:
        f = a.root/"strong"/name/"proof.csv"
        inputs[str(f)] = digest(f)
        if (digest(a.root/"prefix512"/name/"statistics.jsonl") != strong["inputs"]["prefix/"+name]
                or configuration(name, 6, a.root/"qmc")[2][name+".npz"] != center["hashes"][name+".npz"]):
            raise ArithmeticError("Changed model or statistics")
    prepare(a.out, inputs=inputs, models=models, radii=RADII["coarser"], count=512, seed=None)
    count, examples, summary = Counter(), {}, []
    with gzip.GzipFile(a.out/"all.gz", "xb", compresslevel=5, mtime=0) as f:
        for name in models:
            for info, buf, value in lines(a.root, name, bindings):
                write_record(f, info, buf)
                k = info["method"]
                count[k] += 1
                if k not in examples or value < examples[k][0]:
                    examples[k] = value, info, buf
                summary.append(dict(**info, gap_1e12=value))
            print(name, len(summary), flush=True)
    if bindings or (not a.models and len(summary) != 21314):
        raise ValueError("Missing proof links")
    rows = []
    with gzip.GzipFile(a.out/"sample.gz", "xb", compresslevel=5, mtime=0) as f:
        for k in METHODS:
            if k in examples:
                value, info, buf = examples[k]
                write_record(f, info, buf)
                rows.append(dict(**info, gap_1e12=value))
    write_csv(a.out/"sample.csv", rows)
    write_csv(a.out/"indices.csv", summary)
    hashes = {f.name: digest(f) for f in a.out.glob("*.gz")}
    json_dump(a.out/"summary.json", dict(count=count, total=len(summary), sha256=hashes))
    print(count, hashes, flush=True)


if __name__ == "__main__":
    main()
