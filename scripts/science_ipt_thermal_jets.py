"""Compute the thermal coefficients of the proof from a positive rational center."""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path

from cascade_science.ipt_box import I, SCALE
from cascade_science.ipt_neighborhood import rational_center
from cascade_science.thermal_jets import center
from science_ipt_box import encode
from science_ipt_jets import pack
from science_ipt_runs import ROOT, digest, json_dump, prepare


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--size", type=int, default=1536)
    ap.add_argument("--low", type=int, default=128)
    ap.add_argument("--thermal", type=int, default=8192)
    ap.add_argument("--bath", type=Path, default=ROOT/"examples/ipt_neighborhood.json")
    a = ap.parse_args()
    data = json.loads(a.bath.read_text())
    lines = [(Q(e), Q(w)) for e, w in data["lines"]]
    if sum(w for e, w in lines) > 729:
        raise ValueError("Exceeded reference mass")
    beta = I.of(data["beta"])
    mt = "-0.10686489709062352"
    prepare(a.out, seed=None, bath=digest(a.bath), scale=SCALE, mt=mt,
            size=a.size, low=a.low, thermal=a.thermal)
    delta = rational_center(beta, lines, a.thermal)
    print("center ready", flush=True)
    t = center(beta, I.of(mt), delta, a.size, a.low)
    diagnostics = t.pop("diagnostics")
    json_dump(a.out/"coefficients.json", dict(delta=[pack(d) for d in delta],
              diagnostics={k: encode(v) for k, v in diagnostics.items()},
              **{k: [pack(v) for v in values] for k, values in t.items()}))
    print({k: v.b/SCALE for k, v in diagnostics.items()}, flush=True)


if __name__ == "__main__":
    main()
