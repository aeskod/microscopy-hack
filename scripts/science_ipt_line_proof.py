"""Check the actual roots transferred from the contour, also in rescaled energy units at 6 K."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from cascade_science.charge_moments import hybrid_cap
from cascade_science.ipt_contour import Line
from cascade_science.ipt_contour_root import Edges
from cascade_science.radial import Hexagon
from cascade_science.thf_reference import Lattice
from science_ipt_centers import reduce_prefix
from science_ipt_check_evidence import BETA, G, S, METHODS
from science_ipt_ctcheck import read
from science_ipt_eta import Broadened
from science_ipt_evidence import write_record
from science_ipt_line import references, rules
from science_ipt_runs import digest, json_dump, prepare
from science_ipt_strength import decide
from science_ipt_weights import write_csv


def change_unit(g, s, ratio):
    """Round the original FP64 centers times an exact rational factor to the nearest dyadic."""
    if not ratio > 0 or np.shape(g) != (512,) or np.shape(s) != (512,):
        raise ValueError("Require 512 paired centers")
    fields = [g.real, g.imag, s.real, s.imag]
    factors = [G/ratio, G/ratio, S*ratio, S*ratio]
    return np.asarray([[round(Q(float(x))*m) for x in a]
                       for a, m in zip(fields, factors, strict=True)], dtype="<i8").T.copy()


def parameters(root):
    meta = json.loads((root/"run.json").read_text())["settings"]
    standard = "baseline" not in meta
    base = root if standard else Path(meta["baseline"])
    conf = json.loads((base/"run.json").read_text())["settings"]
    model, _, hashes, _, _, _ = references(Path(conf["axis"]))
    if conf["inputs"] != hashes:
        raise ValueError("Changed Matsubara input")
    paths = {root/name for name in ("run.json", "roots.csv", "failed.json")}
    if not standard:
        paths.update([base/"run.json", base/"roots.csv"])
        for f, expect in meta["inputs"].items():
            if digest(Path(f)) != expect:
                raise ValueError("Contour anchor digest mismatch")
    table = read(root/"roots.csv")
    for r in table:
        file = root/r["file"]
        if digest(file) != r["sha256"] or r.get("passed", "True") != "True":
            raise ArithmeticError("Incorrect root input")
        paths.add(file)
    hashes.update({str(f): digest(f) for f in sorted(paths)})
    return conf, model, table, hashes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("source", type=Path)
    a = ap.parse_args()
    cfg, p, rows, inputs = parameters(a.source)
    line = Line(**cfg["contour"])
    length = cfg["length"]
    lat, high = rules(p, length, cfg["radial"])
    independent = Lattice.build(p, length, False) if length else Hexagon(p, 640, False)
    q = Broadened(line, lat, p, order=cfg["tail"], edge=cfg["edge"])
    other = Edges(line, 10 if cfg["tail"] == 12 else 12, .75)
    ratio = Q(line.beta)/BETA
    par = {k: str(Q(getattr(p, k))*(ratio if k in ("gamma", "prime", "u") else 1))
           for k in ("theta", "gamma", "prime", "lam", "u")}
    cap = hybrid_cap(*[par[k] for k in ("theta", "gamma", "prime", "lam")])
    prepare(a.out, source=str(a.source), inputs=inputs, material=par, original=cfg["material"],
            length=length, temperature=cfg["temperature"], beta=str(Q(line.beta)), scale=str(ratio),
            circles=[float(ratio)*1.e-8, float(1/ratio)*1.e-4, float(1/ratio)*.01],
            cap=cap, streams=None)
    results, tally = [], Counter()
    z = 1j*(2*np.arange(512)+1)*np.pi/line.beta
    levels = sorted(set(float(r.get("eta", 0.)) for r in rows))
    if len(levels) > 6:
        raise ValueError("Too many broadenings per witness file")
    with gzip.GzipFile(a.out/"proof.gz", "xb", compresslevel=5, mtime=0) as out:
        for r in rows:
            nu, j = float(r["nu"]), int(r["start"])
            q.eta = float(r.get("eta", 0.))
            with np.load(a.source/r["file"], allow_pickle=False) as f:
                x, s = f["x"], f["sigma"]
            root = q.evaluate(nu, x, s, steps=1)
            if (abs(root.eq.mf-float(r["mu_f"])) > 1.e-10 or max(abs(root.residual)) > 1.e-8
                    or root.diag["ds"] > 1.e-7 or root.record()["excess"] > 0):
                raise ArithmeticError("Candidate changed")
            eq = root.eq
            g = high.green(line.z+eq.shift-s, line.z+eq.mc+1j*eq.gamma)[0]
            base = np.array([g, s])
            gf, sig = q.window.matsubara(base, [1., eq.mass], 512)
            alt = other.matsubara(base, [1., eq.mass], 512)
            err = abs(alt-[gf, sig]).max(axis=1)
            if np.any(gf.imag >= 0) or np.any(sig.imag >= 0):
                raise ArithmeticError("Incompatible sign in the transferred data")
            gp = independent.green(z+eq.shift-sig, z+eq.mc+1j*eq.gamma)[0]
            match = max(abs(gp-gf))
            c = change_unit(gf, sig, ratio)
            lvl = levels.index(q.eta)
            labels = dict(model=cfg["model"], nu=nu, level=lvl, start=j, trial=-1, source=a.source.name)
            header = dict(beta=str(BETA), mf=str(Q(float(eq.mf))*ratio), cap=cap)
            w = dict(**labels, **header, u=par["u"], data=reduce_prefix(c))
            proof = decide(w, "coarser")
            buf = c.tobytes()
            saved = proof["excluded"] and proof["method"] in METHODS and proof["value"] > 0
            if saved:
                info = dict(model=cfg["model"], nu10=round(nu*10), level=lvl, start=j, trial=-1,
                            source=a.source.name, **par, **header, method=proof["method"],
                            witness=proof["witness"], prefix=sha256(buf).hexdigest())
                write_record(out, info, buf)
                tally[proof["method"]] += 1
            results.append(dict(proof, portable=bool(saved), eta=q.eta, tail_g=err[0], tail_s=err[1],
                                independent_g=match, margin=r["margin"], mu_f=r["mu_f"],
                                dyadic=sha256(buf).hexdigest()))
            print(nu, j, q.eta, proof["method"], proof["value"], saved, match, flush=True)
    write_csv(a.out/"index.csv", results)
    json_dump(a.out/"summary.json", dict(input_count=len(results), portable=sum(tally.values()),
              counts=tally, levels=levels, sha256=digest(a.out/"proof.gz")))
    print(len(results), sum(tally.values()), tally, flush=True)


if __name__ == "__main__":
    main()
