"""Replay the degree witness without a matrix inverse, floating point, or BLAS.

Rebuild the nonlinear enclosures from the checked quadrature and thermal files.
Independently replay the recorded preconditioners with Python integer arithmetic.
"""
import argparse
from fractions import Fraction as Q
from pathlib import Path

from cascade_science.affine_disks import U
from cascade_science.coupled_bounds import assemble
from cascade_science.ipt_box import I, SCALE
from science_ipt_degree import basic, inputs, load
from science_ipt_runs import ROOT, digest, json_dump, prepare
from science_ipt_weights import write_csv


def replay_span(record, system, radii, scale):
    """Return two exact rational upper bounds. The supplied success flag cannot certify a row."""
    n = len(record["inverse"])
    if n != len(system) or not record["ok"] or type(scale) is not int or scale <= 0:
        raise ValueError("Invalid operator")
    results = []
    for endpoint in record["ends"]:
        t = Q(endpoint["t"])
        if not 0 <= t <= 1:
            raise ValueError("Invalid homotopy parameter")
        p, q = t.numerator, t.denominator
        den = q*scale*U
        if not endpoint["ok"] or endpoint["denominator"] != den:
            raise ValueError("Unexpected endpoint")
        worst = 0
        for i, row in enumerate(record["inverse"]):
            if len(row) != n or any(type(a) is not int for a in row):
                raise ValueError("Invalid preconditioner")
            # u - R(F, diag(r)u_b - t*image). Each input coordinate is real.
            linear = [0]*n
            linear[i] = den
            constant = error = 0
            for j, (r, f) in enumerate(zip(row, system, strict=True)):
                if j >= 4:
                    linear[j] -= q*r*radii[j]
                a = -q*r if j < 4 else p*r
                constant += a*f["center"]
                error += abs(a)*f["error"]
                coef = f["coefficients"]
                for k in range(n):
                    linear[k] += a*coef[k]
            norm = sum(map(abs, linear))
            total = norm+abs(constant)+error
            if (error < 0 or total >= den or any(endpoint[field][i] != v for field, v in
                    [("linear", norm), ("center", abs(constant)), ("error", error), ("numerator", total)])):
                raise ArithmeticError(f"Invalid enclosure at t={t} row={i}")
            if total > worst or not i:
                worst, idx = total, i
        results.append(dict(t=str(t), worst_row=idx, numerator=worst, denominator=den,
                            ratio_upper_q12=-((-worst*10**12)//den)))
    if len(results) != 2:
        raise ValueError("Two endpoints required")
    return results


def replay(witness):
    n = len(witness["radii"])
    eq, image = witness["equations"], witness["image"]
    if (witness["degree"] is not True or witness["negative"] is not True or
            len(eq) != 4 or len(image) != n-4 or n < 6 or n % 2 or
            witness["affine_scale"] != U or witness["interval_scale"] != SCALE or
            any(len(f["coefficients"]) != n or f["error"] < 0 for f in eq+image)):
        raise ValueError("Not a complete existence certificate")
    args = witness["radii"], witness["inverse_scale"]
    anchor = replay_span(witness["anchor"], eq, *args)
    if any(Q(row["t"]) for row in anchor):
        raise ArithmeticError("Anchor at nonzero t")
    rows = [dict(segment=-1, **anchor[0])]
    start = Q(0)
    for i, rec in enumerate(witness["coverage"]):
        left, right = replay_span(rec, eq+image, *args)
        if Q(left["t"]) != start or Q(right["t"]) <= start:
            raise ArithmeticError("Missing or non-increasing interval")
        rows.extend(dict(segment=i, **row) for row in (left, right))
        start = Q(right["t"])
    if start != 1:
        raise ArithmeticError("Coverage ends early")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--name", default="degree_final")
    a = ap.parse_args()
    source = a.root/a.name
    data, cert = load(source/"run.json"), load(source/"proof.json")
    s = data["settings"]
    if s["probe"] or s["scales"] != ["1"]:
        raise ArithmeticError("Not a proof run")
    for file in ["coupled_bounds", "affine_disks", "degree_bounds"]:
        name = f"src/cascade_science/{file}.py"
        if data["source"][name] != digest(ROOT/name):
            raise ArithmeticError(f"Updated source {file} requires a new certificate")
    grid, hashes = inputs(a.root, s["size"])
    width = Q(s["nu_radius"])
    grid.filling = I.of(2-width, 2+width)
    width = Q(s["u_radius"])
    grid.interaction += I.of(-width, width)
    if sorted(s["inputs"].values()) != sorted(hashes.values()):
        raise ArithmeticError("Upstream data changed")
    box = s["box"][:4]+s["box"][4:]*(2*s["low"])
    radii = [(Q(v)*U).__ceil__() for v in box]
    if cert["radii"] != radii:
        raise ArithmeticError("Incorrect rounding of the continuation box")
    eq, image, history, gap = assemble(grid, radii, s["passes"])
    if (list(map(basic, eq)) != cert["equations"] or list(map(basic, image)) != cert["image"]
            or history != cert["history"] or [gap.a, gap.b] != cert["gap"] or gap.b >= 0):
        raise ArithmeticError("Nonlinear estimates do not reproduce")
    rows = replay(cert)
    prepare(a.out, seed=None, source_run=digest(source/"run.json"), witness=digest(source/"proof.json"),
            inputs=hashes)
    write_csv(a.out/"coverage.csv", rows)
    summary = dict(segments=len(cert["coverage"]), anchor_q12=rows[0]["ratio_upper_q12"],
                   worst_q12=max(r["ratio_upper_q12"] for r in rows[1:]),
                   end_q12=rows[-1]["ratio_upper_q12"], gap_q12=[gap.a*10**12//SCALE,
                   -((-gap.b*10**12)//SCALE)], negative_002=gap.b*500 < -SCALE)
    json_dump(a.out/"summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
