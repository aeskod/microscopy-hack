"""Independent row sums for the secant inequalities, with less cancellation.

Rebuild each nonlinear enclosure. Reuse only the proposed integer inverse.
Interval-project the scalar slopes separately before combining observables.
"""
import argparse
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

from cascade_science.affine_disks import U
from cascade_science.coupled_bounds import assemble, kernel_coefficients
from cascade_science.degree_bounds import INV
from cascade_science.ipt_box import I, SCALE
from cascade_science.secant_bounds import Chords
from science_ipt_degree import basic, load
from science_ipt_degreecheck import replay_span
from science_ipt_runs import ROOT, digest, json_dump, prepare
from science_ipt_secant import original
from science_ipt_weights import write_csv


def reconstruct(box, g, proof, opts, steps):
    """Verify that every possible zero remains in the smaller rectangles."""
    if not steps:
        raise ValueError("No initialization certificate")
    coeffs = kernel_coefficients(g, opts["low"])
    for i, step in enumerate(steps):
        if box != step["radii"]:
            raise ArithmeticError("Box mismatch")
        f, image, history, gap = assemble(g, box, opts["passes"], coeffs)
        records = [basic(row) for row in f+image]
        if (step["equations"]+step["image"] != records or gap.b >= 0 or
                not i and (records != proof["equations"]+proof["image"] or history != proof["history"])):
            raise ArithmeticError("Recomputation changed the affine functions")
        ends = replay_span(step["step"], records, box, INV)
        if any(Q(end["t"]) != 1 for end in ends):
            raise ArithmeticError("Refinement uses an intermediate bath")
        end = step["step"]["ends"][0]
        for curr, prev, coeff in zip(step["output"], box, end["numerator"], strict=True):
            if curr <= 0 or curr > prev or curr*end["denominator"] < prev*coeff:
                raise ArithmeticError("Unsafe contraction")
        box = step["output"]
    return box


def direction_bounds(data, axis):
    """Check integer matrix products, ignoring the producer's verdict."""
    r = data["radii"]
    n = len(r)-2
    if (n < 6 or n % 2 or any(type(v) is not int or v <= 0 for v in r[:n]) or
            r[n:] != ({"U": [0, U], "nu": [U, 0]}[axis]) or
            data["high_direction"] <= 0 or not 0 <= data["diagnostics"]["high"] < data["high_direction"]):
        raise ArithmeticError("Invalid normalization or unresolved high frequencies")
    den = U*INV
    records = data["equations"]+data["image"]
    if len(records) != n or len(data["equations"]) != 4:
        raise ArithmeticError("Missing rows")
    for f in records:
        if f["center"] or f["error"] < 0 or len(f["coefficients"]) != n+2:
            raise ArithmeticError("Invalid linear enclosure")
    jac = np.array([row["coefficients"] for row in records], dtype=object)
    if jac[:, n+int(axis == "nu")].any():
        raise ArithmeticError("Leaking perpendicular directions")
    jac[4:] *= -1
    jac[4:, 4:n] += np.diag(np.asarray(r[4:n], dtype=object))
    op = np.array(data["inverse"], dtype=object)
    if op.shape != (n, n) or any(type(v) is not int for v in op.ravel()):
        raise ArithmeticError("Noninteger or malformed preconditioner")
    correction = op@jac
    correction[:, :n] -= np.eye(n, dtype=object)*den
    err = abs(op)@np.array([row["error"] for row in records], dtype=object)
    drift = abs(correction[:, :n]).sum(axis=1)
    slope = -correction[:, n:].sum(axis=1)
    full = err+drift+abs(slope)
    if max(full) >= den:
        raise ArithmeticError("Possible normalized secant on a face")
    coordinate = []
    for i in range(n):
        row = data["bounds"][i]
        if (row["denominator"], row["center"], row["error"], row["linear"]) != (
                den, slope[i], err[i], drift[i]):
            raise ArithmeticError("Inconsistent row certificate")
        ratio = Q(r[i], den*U)
        coordinate.append(I.of((slope[i]-err[i]-drift[i])*ratio, (slope[i]+err[i]+drift[i])*ratio))
    nbox = I(*data["nbox"])
    if axis == "nu":
        # X = <(M-4)²>/2. The difference of n² has multiplier n1+n2.
        value = 2*(coordinate[2]+49*(2*nbox-1)*coordinate[0])/3
    else:
        value = coordinate[3]+8*(I.of("47.955")-I.of("49.25344797926163"))*coordinate[0]
    return value, Q(max(full), den), Q(data["diagnostics"]["high"], data["high_direction"])


def enclosure(v):
    return [v.a*10**12//SCALE, -((-v.b*10**12)//SCALE)]


def check(root, name):
    source = root/name
    g, proof, opts, hashes, ctrl = original(root)
    settings = load(source/"run.json")
    for file in ("secant_bounds", "thermal_secants", "atomic_jets"):
        path = f"src/cascade_science/{file}.py"
        if settings["source"][path] != digest(ROOT/path):
            raise ArithmeticError(f"Regenerate {name} after changing {file}")
    if (settings["settings"]["grid"] != ctrl["grid"] or
            sorted(settings["settings"]["inputs"].values()) != sorted(hashes.values())):
        raise ArithmeticError("Wrong model or inputs")
    for p in ("refinement", "U", "nu", "run"):
        f = source/(p+".json")
        hashes[str(f)] = digest(f)
    steps = load(source/"refinement.json")
    box = reconstruct(proof["radii"], g, proof, opts, steps)
    obj = Chords(g, box, opts["passes"])
    results = []
    obs = {}
    for axis in ("nu", "U"):
        saved = load(source/f"{axis}.json")
        if (saved["nbox"] != [obj.n.a, obj.n.b] or saved["affine_scale"] != U or
                saved["interval_scale"] != SCALE or saved["inverse_scale"] != INV):
            raise ArithmeticError("Inconsistent scales or occupation")
        eq, image, diag = obj.system(saved["radii"], saved["high_direction"])
        if (any(f.x or f.y or any(b for a, b in f.d) for f in eq+image) or diag != saved["diagnostics"]
                or saved["equations"] != list(map(basic, eq)) or saved["image"] != list(map(basic, image))):
            raise ArithmeticError("Secant coefficients did not reproduce")
        v, finite, tail = direction_bounds(saved, axis)
        lo, hi = enclosure(v)
        results.append(dict(axis=axis, finite_q12=(finite*10**12).__ceil__(),
                            high_q12=(tail*10**12).__ceil__(), lo_q12=lo, hi_q12=hi))
        obs[axis] = v
    diff = obs["U"]-obs["nu"]
    if diff.a <= 0:
        raise ArithmeticError("No certified separation")
    area = 4*Q(opts["nu_radius"])*Q(opts["u_radius"])
    verdict = dict(grid=ctrl["grid"], domain="continuous" if not ctrl["grid"] else "finite",
                   damping=ctrl["damping"], positive_axis="U", unique_within_box=True,
                   separation_q12=enclosure(diff), area=str(area),
                   work_upper_q24=(-Q(diff.a, SCALE)*area*10**24).__ceil__())
    return hashes, results, verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", default="secants")
    a = ap.parse_args()
    hashes, rows, info = check(a.root, a.name)
    prepare(a.out, inputs=hashes, seed=None)
    write_csv(a.out/"summary.csv", rows)
    json_dump(a.out/"verified.json", info)
    print(info)


if __name__ == "__main__":
    main()
