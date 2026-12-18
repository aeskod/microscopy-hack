"""Isolated causal test for a frozen GPU lattice with the same number of points."""
import argparse
from pathlib import Path

import numpy as np

from science_ipt_real_mesh import Fixed, geometry
from science_ipt_replay import setup
from science_ipt_runs import CONTROL, ROOT, digest, json_dump, prepare
from science_ipt_weights import write_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--source", type=Path, default=Path("outputs/runs/control"))
    ap.add_argument("--patched", type=Path)
    a = ap.parse_args()
    cfg, p, _ = setup(a.source)
    import thf
    from ipt_gpu import symmetric

    patch = ROOT/"examples/ipt_quadrature_cache.patch"
    file = Path(symmetric.__file__).resolve()
    if (file != (a.patched or ROOT/"src").resolve()/"ipt_gpu/symmetric.py" or cfg["model"] != CONTROL
            or (a.patched is not None) != hasattr(symmetric, "_snapshot")):
        raise ValueError("Loaded an unexpected module")
    path = a.source/"cpu/nu_+1.80.npz"
    st = Fixed.load(path, p)
    prepare(a.out, inputs={str(path): digest(path)}, patch=digest(patch), loaded=digest(file),
            patched=bool(a.patched), length=12, seed=None)
    ks, weights, geo = geometry(p, 12)
    rows, held = [], []
    base = weights[0].copy()

    def case(label, points, wgt, grid):
        args = points, wgt, grid, st.beta, 1.
        prev = symmetric.lattice(points, wgt, None, grid, st.beta, 1.)
        fresh = symmetric.Workspace(*args)
        a0, a1 = st.gpu(prev), st.gpu(fresh)
        row = dict(case=label, same=bool(held and prev is held[-1]),
                   err=float(abs(a0-a1).max()), error_k=float(abs(prev.k.get()-fresh.k.get()).max())
                   if prev.k.shape == fresh.k.shape else None)
        held.append(prev)
        rows.append(row)

    case("baseline", ks, base, st.w)
    case("equal_copies", ks.copy(), base.copy(), st.w.copy())
    for method, new in zip(("outer4", "outer8"), weights[1:], strict=True):
        base[:] = new
        case(method, ks, base, st.w)
    base[:] = weights[0]
    case("restored", ks, base, st.w)
    case("different_points", ks*.99, base, st.w)
    case("restored_points", ks, base, st.w)
    # Isolate transfer to the device. A nonuniform w is not used to infer a physical density.
    energy = st.w.copy()
    energy[len(energy)//2] += .01
    case("different_center", ks, base, energy)
    case("restored_grid", ks, base, st.w)
    saved = thf.GAMMA
    try:
        thf.GAMMA *= 1.01
        case("new_matrix", ks, base, st.w)
    finally:
        thf.GAMMA = saved
    case("restore_matrix", ks, base, st.w)
    write_csv(a.out/"cache.csv", rows)
    json_dump(a.out/"geometry.json", geo)
    if not rows[1]["same"] or rows[1]["err"] != 0:
        raise ArithmeticError("Unexpected change on an identical copy")
    if a.patched:
        if any(r["err"] != 0 or r["same"] != (r["case"] == "equal_copies") for r in rows):
            raise ArithmeticError("Incorrect reuse after applying patch")
    elif any(not rows[j]["same"] or rows[j]["err"] < .001 for j in (2, 3)):
        raise ArithmeticError("Unable to reproduce original result")
    print(file, len(rows), max(r["err"] for r in rows), flush=True)


if __name__ == "__main__":
    main()
