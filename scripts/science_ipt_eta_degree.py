"""Check the sign of D-D_min or locate an exact crossing, and exclude Phi_5 >= 0."""
import argparse
from fractions import Fraction as Q
from pathlib import Path

from cascade_science.affine_disks import U
from cascade_science.coupled_bounds import Grid, LOCAL_U, kernel_coefficients
from cascade_science.degree_bounds import INV, index_test
from cascade_science.eta_bounds import assemble
from cascade_science.hexagon_bounds import PI
from cascade_science.ipt_box import I, SCALE
from cascade_science.ipt_exclusion import square
from science_ipt_box import encode
from science_ipt_degree import basic, bound, load, load_arrays, provenance, validate_moments
from science_ipt_degreecheck import replay_span
from science_ipt_eta_tables import reference
from science_ipt_runs import ROOT, digest, json_dump, prepare
from science_ipt_weights import write_csv


def control_inputs(root, size):
    files = [root/(f+".json") for f in ("control", "run", "jets", "static", "coefficients")]
    hashes = {str(p): digest(p) for p in files}
    data = load(files[0])
    settings = provenance(root, "eta_tables", ("lattice_jets", "mesh_bounds", "thermal_jets", "thermal_polynomial"))
    if settings["case"] != digest(files[0]) or settings["scale"] != SCALE or not 1024 <= size <= settings["size"]:
        raise ArithmeticError("Mismatched control tables")
    path = "scripts/science_ipt_tables.py"
    if load(files[1])["source"].get(path) != digest(ROOT/path):
        raise ArithmeticError("Rebuild the thermal and lattice tables")
    args, (v, k2), lines = reference(data, size)
    if load(files[3]) != dict(mass=encode(v), k2=encode(k2)):
        raise ArithmeticError("Inconsistent mesh moments")
    beta, mt, mc = (I.of(data[key]) for key in ("beta", "m", "mu_c"))
    validate_moments(v, lines, mc, (2*size+1)*PI/beta)
    rows, thermal = load_arrays(size, args, load(files[2]), beta, mt, lines, load(files[4]))
    n, x = (I.of(data["vf"])+4)/8, I.of(data["strength"])/square(LOCAL_U)
    g = Grid(beta, n, mt, x, mc, v, rows, thermal, k2, I.of(data["damping"]), I.of(data["nu"]))
    return g, data["constraint"], I.of(data["eta"]), hashes


def expand(box, low):
    if (not 1 <= low <= 128 or len(box) != 5 or any(Q(v) <= 0 for v in box)):
        raise ValueError("Invalid continuation cylinder")
    return [(Q(v)*U).__ceil__() for v in box[:4]+[box[4]]*(2*low)]


def verify_sign(tag, result):
    gap, eta, phi = (result[k] for k in ("gap", "eta", "phi"))
    sign = (tag == "lo" and gap.a > 0 and eta == I.of(0)
            or tag == "hi" and gap.b < 0 and eta == I.of(".25")
            or tag == "root" and gap == I.of(0) and 0 < eta.a <= eta.b < SCALE//4)
    return sign and phi.b < 0


def numerical_proposal(g, tag, eta, config, out):
    s = config
    coeffs = kernel_coefficients(g, s["low"])
    for i, factor in enumerate(s["scales"]):
        box = [Q(t)*Q(factor) for t in s["box"]]
        radii = expand(box, s["low"])
        fs, image, history, result = assemble(g, radii, tag, eta, s["passes"], coeffs)
        anchor, spans, ok = index_test(fs, image, radii, s["depth"], s["probe"])
        enc = {k: encode(v) for k, v in result.items()}
        saved = dict(affine_scale=U, interval_scale=SCALE, inverse_scale=INV, radii=radii, history=history,
                     anchor=anchor, coverage=spans, degree=ok, result=enc,
                     equations=[basic(v) for v in fs], image=[basic(v) for v in image])
        json_dump(out/("proof.json" if not s["probe"] else f"trial_{i}.json"), saved)
        print("RESULT", factor, ok, len(spans), verify_sign(tag, result),
              {k: list(map(float, result[k].fractions())) for k in ("eta", "gap", "phi")}, flush=True)
        print("INPUT", [[v.x/U, v.err/U] for v in fs], flush=True)
        print("THERMAL", [[v[name]/U for name in ("high_start", "err_thermal", "ratio")] for v in history])
        for span in ([anchor]+spans if s["probe"] else [anchor, spans[-1]]):
            e = span["ends"][-1]
            vals = bound(e)
            print(e["t"], *[round(t, 7) for t in vals[:4]], "max", max(vals),
                  vals.index(max(vals)), flush=True)
        if not s["probe"] and not (ok and verify_sign(tag, result)):
            raise ArithmeticError("Degree or observable not verified")


def replay(cert, eq, image, radii):
    """Integer-only verification of the preconditioners, endpoints and coverage."""
    n = len(radii)
    if (cert["degree"] is not True or cert["radii"] != radii or len(eq) != 4 or len(image) != n-4
            or cert["affine_scale"] != U or cert["interval_scale"] != SCALE
            or any(len(t.d) != n or t.y or any(b for a, b in t.d) for t in eq+image)
            or list(map(basic, eq)) != cert["equations"] or list(map(basic, image)) != cert["image"]):
        raise ValueError("Inconsistent continuation operator")
    args = radii, cert["inverse_scale"]
    anchor = replay_span(cert["anchor"], cert["equations"], *args)
    if any(Q(row["t"]) for row in anchor):
        raise ArithmeticError("Anchor at nonzero t")
    rows = [dict(segment=-1, **anchor[0])]
    start = Q(0)
    for i, span in enumerate(cert["coverage"]):
        left, right = replay_span(span, cert["equations"]+cert["image"], *args)
        if Q(left["t"]) != start or Q(right["t"]) <= start:
            raise ArithmeticError("Coverage is not a partition")
        rows.extend(dict(segment=i, **entry) for entry in (left, right))
        start = Q(right["t"])
    if start != 1:
        raise ArithmeticError("Coverage incomplete")
    return rows


def check(out, root, source):
    data, cert = load(source/"run.json"), load(source/"proof.json")
    s = data["settings"]
    if s["probe"] or s["scales"] != ["1"]:
        raise ValueError("Need a proof run")
    for key in ("affine_disks", "eta_bounds", "coupled_bounds", "degree_bounds"):
        path = f"src/cascade_science/{key}.py"
        if data["source"][path] != digest(ROOT/path):
            raise ArithmeticError(f"Updated source {path} requires a new proof")
    g, tag, eta, hashes = control_inputs(root, s["size"])
    if sorted(s["inputs"].values()) != sorted(hashes.values()) or s["constraint"] != tag:
        raise ArithmeticError("Upstream table change")
    radii = expand(s["box"], s["low"])
    eq, image, history, result = assemble(g, radii, tag, eta, s["passes"])
    if (cert["history"] != history or cert["result"] != {k: encode(v) for k, v in result.items()}
            or not verify_sign(tag, result)):
        raise ArithmeticError("Sign test failed")
    rows = replay(cert, eq, image, radii)
    q = 10**12
    summary = dict(constraint=tag, segments=len(cert["coverage"]), anchor_q12=rows[0]["ratio_upper_q12"],
                   worst_q12=max(r["ratio_upper_q12"] for r in rows[1:]), end_q12=rows[-1]["ratio_upper_q12"],
                   interval_q12={k: [v.a*q//SCALE, -((-v.b*q)//SCALE)] for k, v in result.items()})
    prepare(out, seed=None, source_run=digest(source/"run.json"), witness=digest(source/"proof.json"),
            inputs=hashes)
    write_csv(out/"coverage.csv", rows)
    json_dump(out/"summary.json", summary)
    print(summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("--verify", type=Path)
    ap.add_argument("--size", type=int, default=1536)
    ap.add_argument("--low", type=int, default=32)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--box", nargs=5, type=Q, default=list(map(Q, [".000001", ".00002", ".000005", ".00006", ".0001"])))
    ap.add_argument("--scales", type=Q, nargs="+", default=[Q(1)])
    a = ap.parse_args()
    if a.verify:
        check(a.out, a.root, a.verify)
        return
    if not a.probe and a.scales != [Q(1)]:
        ap.error("Use --probe to explore multiple boxes")
    g, tag, eta, hashes = control_inputs(a.root, a.size)
    settings = dict(inputs=hashes, seed=None, probe=a.probe, size=a.size, low=a.low, passes=a.passes,
                    depth=a.depth, constraint=tag, box=list(map(str, a.box)), scales=list(map(str, a.scales)))
    prepare(a.out, **settings)
    numerical_proposal(g, tag, eta, settings, a.out)


if __name__ == "__main__":
    main()
