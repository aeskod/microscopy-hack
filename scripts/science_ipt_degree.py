"""Check a Leray-Schauder continuation box for the full continuous THF+IPT equation."""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path

from cascade_science.affine_disks import U, up
from cascade_science.coupled_bounds import Grid, LOCAL_U, assemble, kernel_coefficients
from cascade_science.degree_bounds import INV, index_test
from cascade_science.hexagon_bounds import PI, variance
from cascade_science.ipt_box import C, I, SCALE
from cascade_science.ipt_exclusion import inverse, square
from cascade_science.ipt_neighborhood import rational_center
from science_ipt_box import encode
from science_ipt_hexagon import arguments
from science_ipt_jets import pack
from science_ipt_runs import ROOT, digest, json_dump, prepare
from science_ipt_tables import reference


def load(path):
    return json.loads(path.read_text())


def unpack(v):
    if len(v) != 4:
        raise ValueError("Expected a pair of intervals")
    return C(I(*v[:2]), I(*v[2:]))


def provenance(folder, producer, extra):
    run = load(folder/"run.json")
    common = ("rational_bounds", "ipt_box", "ipt_exclusion", "ipt_neighborhood", "hexagon_bounds")
    source = [f"src/cascade_science/{s}.py" for s in common+extra]
    source.extend(f"scripts/science_ipt_{s}.py" for s in ("box", "hexagon", "jets", producer))
    for s in set(source):
        if run["source"].get(s) != digest(ROOT/s):
            raise ArithmeticError(f"Rebuild {folder} with the current {s}")
    return run["settings"]


def validate_moments(v, lines, mc, omega):
    m1 = I.of(sum(e*w for e, w in lines))
    # Resolvent remainder times omega^2, also valid for a remote pole.
    lower = Q(omega.a, SCALE)
    tail = sum(w*e*e/max(lower, abs(e)) for e, w in lines)
    if ((v-I.of(sum(w for _, w in lines))).radius() > SCALE//10000
            or m1.radius()+I.of(tail).b > 20000*SCALE
            or (m1+v*(mc+I.of("-.1", ".1"))).radius()+v.b > 2000*SCALE
            or (I.of(tail)*omega).b > 35000000*SCALE):
        raise ArithmeticError("Tail constants fail")


def load_arrays(size, args, jets, beta, mt, lines, coeffs):
    if [r["j"] for r in jets[:size]] != list(range(size)):
        raise ArithmeticError("Invalid integration table")
    if any(r["argument"] != [pack(z) for z in arg] for r, arg in zip(jets[:size], args, strict=True)):
        raise ArithmeticError("Lattice center does not match")
    values = [([unpack(p) for p in r["argument"]], [unpack(p) for p in r["value"]]) for r in jets[:size]]
    thermal = {k: list(map(unpack, coeffs[k])) for k in ("value", "dm", "a", "b", "weiss", "delta")}
    for j, d in enumerate(rational_center(beta, lines, size)):
        if thermal["delta"][j] != d or thermal["weiss"][j] != inverse(C(mt, (2*j+1)*PI/beta)-d):
            raise ArithmeticError("Thermal center does not match")
    return values, thermal


def control_inputs(root, size):
    files = [root/(f+".json") for f in ("control", "run", "jets", "static", "coefficients")]
    hashes = {str(p): digest(p) for p in files}
    data = load(files[0])
    settings = provenance(root, "tables", ("lattice_jets", "mesh_bounds", "thermal_jets", "thermal_polynomial"))
    if settings["case"] != digest(files[0]) or settings["scale"] != SCALE or not 1024 <= size <= settings["size"]:
        raise ArithmeticError("Mismatched control tables")
    args, (v, k2), lines = reference(data, size)
    if load(files[3]) != dict(mass=encode(v), k2=encode(k2)):
        raise ArithmeticError("Inconsistent mesh moments")
    beta, mt, mc = (I.of(data[key]) for key in ("beta", "m", "mu_c"))
    validate_moments(v, lines, mc, (2*size+1)*PI/beta)
    rows, thermal = load_arrays(size, args, load(files[2]), beta, mt, lines, load(files[4]))
    n, x = (I.of(data["vf"])+4)/8, I.of(data["strength"])/square(LOCAL_U)
    return Grid(beta, n, mt, x, mc, v, rows, thermal, k2, I.of(data["damping"])), hashes


def inputs(root, size):
    if (root/"control.json").exists():
        return control_inputs(root, size)
    lat, th = root/"jets", root/"thermal_bound"
    case, bath = ROOT/"examples/ipt_hexagon.json", ROOT/"examples/ipt_neighborhood.json"
    files = [case, bath, lat/"run.json", th/"run.json", lat/"static.json", lat/"jets.json", th/"coefficients.json"]
    hashes = {str(p): digest(p) for p in files}
    left = provenance(lat, "jets", ("lattice_jets",))
    right = provenance(th, "thermal_jets", ("thermal_polynomial", "thermal_jets"))
    if (left["case"] != digest(case) or left["bath"] != digest(bath) or left["bath"] != right["bath"]
            or left["scale"] != SCALE or right["scale"] != SCALE
            or not 1024 <= size <= min(left["size"], right["size"])):
        raise ArithmeticError("Inconsistent input certificates")
    static, data, ref = load(lat/"static.json"), load(case), load(bath)
    if (data["beta"] != ref["beta"] or ref["u"] != "58.16" or data["nu"] != "2"
            or Q(data["beta"]) != Q(4505353749043757, 4503599627370496)
            or Q(data["mu_c"]) != Q(static["mu_c"])):
        raise ValueError("Inconsistent control")
    v = I(*static["variance"])
    for table, cap in [(data, 1000), (ref, 729)]:
        lines = [(Q(e), Q(w)) for e, w in table["lines"]]
        if any(w <= 0 for _, w in lines) or sum(w for _, w in lines) > cap:
            raise ArithmeticError("Input is not a positive finite measure of allowed mass")
    if v != variance():
        raise ArithmeticError("Inconsistent hybridization mass")
    _, args, _ = arguments(data, ref, size, Q(".001"))
    beta, mt = I.of(data["beta"]), I.of(right["mt"])
    validate_moments(v, lines, I.of(data["mu_c"]), (2*size+1)*PI/beta)
    values, thermal = load_arrays(size, args, load(lat/"jets.json"), beta, mt, lines, load(th/"coefficients.json"))
    n = (I.of(data["vf"])+4)/8
    x = I.of("955.7548020807776")/square(LOCAL_U)
    return Grid(I.of(data["beta"]), n, I.of(right["mt"]), x, I.of(data["mu_c"]), v, values, thermal), hashes


def basic(r):
    return dict(center=r.x, coefficients=[a for a, b in r.d], error=r.err)


def bound(end):
    return [v/end["denominator"] for v in end["numerator"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--size", type=int, default=1536)
    ap.add_argument("--low", type=int, default=24)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--nu-radius", type=Q, default=Q(0))
    ap.add_argument("--u-radius", type=Q, default=Q(0))
    ap.add_argument("--box", nargs=5, type=Q, default=list(map(Q, [".00001", ".0003", ".00002", ".004", ".001"])))
    ap.add_argument("--scales", type=Q, nargs="+", default=[Q(1)])
    a = ap.parse_args()
    if (not 1 <= a.low <= 128 or not a.probe and a.scales != [Q(1)]
            or any(s <= 0 for s in a.box+a.scales) or
            not 0 <= a.nu_radius <= Q(".01") or not 0 <= a.u_radius <= Q(".01")):
        ap.error("Invalid continuation box")
    g, hashes = inputs(a.root, a.size)
    g.filling = I.of(2-a.nu_radius, 2+a.nu_radius)
    g.interaction = LOCAL_U+I.of(-a.u_radius, a.u_radius)
    prepare(a.out, inputs=hashes, seed=None, probe=a.probe, size=a.size, low=a.low, passes=a.passes,
            depth=a.depth, nu_radius=str(a.nu_radius), u_radius=str(a.u_radius),
            box=list(map(str, a.box)), scales=list(map(str, a.scales)))
    coeffs = kernel_coefficients(g, a.low)
    print("coefficient grid ready", a.size, a.low, flush=True)
    for i, factor in enumerate(a.scales):
        radii = [up(v.numerator*U, v.denominator) for v in
                 [r*factor for r in a.box[:4]+[a.box[4]]*(2*a.low)]]
        fs, change, history, gap = assemble(g, radii, a.passes, coeffs)
        anchor, spans, ok = index_test(fs, change, radii, a.depth, a.probe)
        saved = dict(affine_scale=U, interval_scale=SCALE, inverse_scale=INV, radii=radii, history=history,
                     anchor=anchor, coverage=spans, degree=ok, negative=gap.b < 0, gap=encode(gap),
                     equations=[basic(v) for v in fs], image=[basic(v) for v in change])
        json_dump(a.out/("proof.json" if not a.probe else f"trial_{i}.json"), saved)
        print("RESULT", str(factor), ok, len(spans), [float(z) for z in gap.fractions()], flush=True)
        print("INPUT", [[v.x/U, v.err/U] for v in fs], flush=True)
        print("THERMAL", [[v[name]/U for name in ("high_start", "err_thermal", "ratio")] for v in history])
        for s in ([anchor]+spans if a.probe else [anchor, spans[-1]]):
            e = s["ends"][-1]
            vals = bound(e)
            print(e["t"], *[round(t, 8) for t in vals[:4]], "max", max(vals), vals.index(max(vals)), flush=True)
        if not a.probe and not (ok and gap.b < 0):
            raise SystemExit("Existence with negative margin not established")


if __name__ == "__main__":
    main()
