"""Validate local uniqueness and unequal thermodynamic secants in the closed THF lattice."""
import argparse
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

from cascade_science.affine_disks import U, up
from cascade_science.coupled_bounds import assemble, kernel_coefficients
from cascade_science.degree_bounds import INV, check, rows
from cascade_science.ipt_box import I, SCALE
from cascade_science.secant_bounds import Chords
from science_ipt_degree import basic, inputs, load
from science_ipt_degreecheck import replay, replay_span
from science_ipt_runs import ROOT, digest, json_dump, prepare
from science_ipt_weights import write_csv


# Bounds for directions, not for the distances to a root. Order n,m,x,c,
# each bath coordinate below k, and sup w²|dDelta| above k.
DIRECTIONS = {"nu": (".15", "26", ".5", "430", "82", "410000"),
              "U": (".0026", ".12", ".005", "1.4", ".25", "1600")}


def scales(axis, k):
    a = [int((Q(v)*U).__ceil__()) for v in DIRECTIONS[axis]]
    return a[:4]+[a[4]]*(2*k)+[U*int(axis == "nu"), U*int(axis == "U")], a[5]


def system(eq, image, radii, axis):
    """Integer linear map on state directions, one parameter column, and remainder."""
    n = len(radii)-2
    col = n+int(axis == "U")
    if len(eq) != 4 or len(image)+4 != n or axis not in DIRECTIONS:
        raise ValueError("Invalid dimensions")
    mat, ext, error = [], [], []
    for i, row in enumerate(eq+image):
        coef = row["coefficients"]
        if (row["center"] != 0 or row["error"] < 0 or len(coef) != n+2
                or coef[2*n+1-col] != 0):
            raise ValueError("Nonhomogeneous or invalid tangent system")
        sign = 1 if i < 4 else -1
        v = [sign*c for c in coef[:n]]
        if i >= 4:
            v[i] += radii[i]
        mat.append(v)
        ext.append(sign*coef[col])
        error.append(row["error"])
    return mat, ext, error


def propose(mat):
    inv = np.linalg.inv(np.asarray(mat, dtype=float)/float(U))
    return [[round(float(c)*INV) for c in row] for row in inv]


def functional(mat, ext, err, inverse_row, lhs):
    """Bound a linear functional of a solution, using scalar integer operations."""
    n = len(lhs)
    if len(inverse_row) != n or any(type(x) is not int for x in inverse_row):
        raise ValueError("Malformed inverse")
    den = INV*U
    res = [v*den for v in lhs]
    center, error = 0, 0
    for r, v, b, e in zip(inverse_row, mat, ext, err, strict=True):
        center -= r*b
        error += abs(r)*e
        for j, value in enumerate(v):
            res[j] -= r*value
    norm = sum(map(abs, res))
    return dict(center=center, error=error, linear=norm, radius=norm+error, denominator=den)


def interval(axis, nbox, radii, matrix, op):
    """Use the same inverse on a specific combination to retain correlations."""
    n = len(matrix)
    if axis == "nu":
        # X = 8 + (2/3) (x - 49 n(1-n)).
        lo, hi = nbox.fractions()
        weights = {0: Q(98, 3)*(lo+hi-1), 2: Q(2, 3)}
        extra = Q(98, 3)*(hi-lo)*Q(radii[0], U)
    else:
        # At fixed total filling dmu = dmu_c + 8 (W-V) dn.
        weights = {0: 8*(Q("47.955")-Q("49.25344797926163")), 3: Q(1)}
        extra = Q(0)
    a = [weights.get(i, Q(0))*Q(radii[i], U) for i in range(n)]
    unit = 1
    for k in weights:
        unit *= a[k].denominator
    lhs = [int(s*unit) for s in a]
    if any(s*unit != v for s, v in zip(a, lhs, strict=True)):
        raise ValueError("Inexact unit conversion")
    inv = [sum(lhs[i]*matrix[i][j] for i in weights) for j in range(n)]
    test = functional(*op, inv, lhs)
    center = Q(test["center"], unit*test["denominator"])
    width = Q(test["radius"], unit*test["denominator"])+extra
    return center-width, center+width


def validate(axis, record, nbox, radii, high):
    matrix = record["inverse"]
    n = len(radii)-2
    if len(matrix) != n:
        raise ValueError("Wrong dimensions")
    op = system(record["equations"], record["image"], radii, axis)
    results = []
    for i, r in enumerate(matrix):
        row = [int(i == j) for j in range(n)]
        results.append(functional(*op, r, row))
    worst = max(Q(abs(a["center"])+a["radius"], a["denominator"]) for a in results)
    tail = Q(record["diagnostics"]["high"], high)
    lo, hi = interval(axis, nbox, radii, matrix, op)
    return dict(worst=worst, tail=tail, lo=lo, hi=hi), results


def original(root):
    folder = root/"degree"
    data, cert = load(folder/"run.json"), load(folder/"proof.json")
    s = data["settings"]
    if s["probe"] or s["scales"] != ["1"]:
        raise ValueError("No degree certificate")
    for file in ["coupled_bounds", "affine_disks", "degree_bounds"]:
        name = f"src/cascade_science/{file}.py"
        if data["source"][name] != digest(ROOT/name):
            raise ArithmeticError("Changed degree computation")
    grid, hashes = inputs(root, s["size"])
    if sorted(s["inputs"].values()) != sorted(hashes.values()):
        raise ArithmeticError("Changed base tables")
    nu, du = Q(s["nu_radius"]), Q(s["u_radius"])
    if nu <= 0 or du <= 0 or grid.damping.a or grid.damping.b:
        raise ValueError("A nonzero parameter rectangle and zero damping are required")
    grid.filling = I.of(2-nu, 2+nu)
    grid.interaction += I.of(-du, du)
    controls = load(root/"control.json")
    replay(cert)
    for path in (folder/"run.json", folder/"proof.json"):
        hashes[str(path)] = digest(path)
    return grid, cert, s, hashes, controls


def tighten(g, cert, opts, rounds):
    """Necessary bounds for every t=1 zero by repeated substitution of the radius."""
    radii = cert["radii"]
    if len(radii) != 4+2*opts["low"]:
        raise ValueError("Invalid continuation box")
    coeffs = kernel_coefficients(g, opts["low"])
    records = []
    for i in range(rounds):
        f, image, history, gap = assemble(g, radii, opts["passes"], coeffs)
        eq = list(map(basic, f))
        bath = list(map(basic, image))
        if not i and (cert["equations"] != eq or cert["image"] != bath or cert["history"] != history
                      or cert["gap"] != [gap.a, gap.b] or gap.b >= 0):
            raise ArithmeticError("Starting certificate did not replay")
        witness = check(*rows(f+image, radii), Q(1), Q(1))
        replay_span(witness, eq+bath, radii, INV)
        endpoint = witness["ends"][0]
        smaller = [up(v*a, endpoint["denominator"]) for v, a in
                   zip(radii, endpoint["numerator"], strict=True)]
        if any(not 0 < new <= old for new, old in zip(smaller, radii, strict=True)):
            raise ArithmeticError("Invalid root refinement")
        records.append(dict(radii=radii, equations=eq, image=bath, step=witness, output=smaller))
        radii = smaller
        print("refined", i+1, [v/U for v in radii[:4]], max(radii[4:])/U, flush=True)
    return radii, records


def run_one(obj, axis):
    radii, high = scales(axis, obj.k)
    equations, image, diag = obj.system(radii, high)
    if any(r.x or r.y or any(b for _, b in r.d) for r in equations+image):
        raise ArithmeticError("Expected homogeneous, real outputs")
    record = dict(radii=radii, high_direction=high, equations=list(map(basic, equations)),
                  image=list(map(basic, image)), diagnostics=diag)
    mat, _, _ = system(record["equations"], record["image"], radii, axis)
    record["inverse"] = propose(mat)
    result, record["bounds"] = validate(axis, record, obj.n, radii, high)
    return record, result


def rounded(axis, result):
    scale = 10**12
    return dict(direction=axis, **{k+"_q12": (v*scale).__floor__() if k == "lo" else (v*scale).__ceil__()
                                  for k, v in result.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    if not 1 <= a.rounds <= 5:
        ap.error("Invalid number of box refinements")
    grid, cert, s, hashes, control = original(a.root)
    prepare(a.out, seed=None, grid=control["grid"], damping=control["damping"], inputs=hashes,
            directions=DIRECTIONS, rounds=a.rounds, degree_settings=s)
    box, refinement = tighten(grid, cert, s, a.rounds)
    json_dump(a.out/"refinement.json", refinement)
    obj = Chords(grid, box, s["passes"])
    results = {}
    for axis in DIRECTIONS:
        record, result = run_one(obj, axis)
        results[axis] = result
        record.update(nbox=[obj.n.a, obj.n.b], inverse_scale=INV, affine_scale=U, interval_scale=SCALE)
        json_dump(a.out/f"{axis}.json", record)
        print(axis, {k: float(v) for k, v in result.items()}, flush=True)
    valid = all(0 <= row[k] < 1 for row in results.values() for k in ("worst", "tail"))
    separation = results["U"]["lo"]-results["nu"]["hi"]
    area = 4*Q(s["nu_radius"])*Q(s["u_radius"])
    write_csv(a.out/"summary.csv", [rounded(k, row) for k, row in results.items()])
    info = dict(unique=valid, inconsistent=valid and separation > 0,
                area=str(area), separation_q12=(separation*10**12).__floor__(),
                work_upper_q24=(-separation*area*10**24).__ceil__())
    json_dump(a.out/"verdict.json", info)
    print(info)
    if not info["inconsistent"]:
        raise SystemExit("The secant proof did not close")


if __name__ == "__main__":
    main()
