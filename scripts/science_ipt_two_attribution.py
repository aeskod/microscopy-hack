"""Cross-evaluate the second cascade on fixed CPU and eighth fields."""

import argparse
import csv
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.signal import fftconvolve
from scipy.stats import rankdata

from cascade_science.thf_reference import Lattice, Model

KB = .08617333262
BETA = 1/(11.6*KB)
ETA = .25
TARGET = 2.
FWHM = 4.036490689932768
STEPS = {"cpu": .25, "eighth": .03125}
OBS_GRID = np.arange(-144, 145)/4


@dataclass
class Fields:
    w: np.ndarray
    sigma: np.ndarray
    mu: float
    vf: float
    vc: float


def grid(step):
    return np.arange(-round(300/step), round(300/step)+1)*step


def move(fields, w, method="pchip"):
    if np.array_equal(w, fields.w):
        return fields
    if method == "pchip":
        transform = lambda x: PchipInterpolator(fields.w, x)(w)
    else:
        transform = lambda x: np.interp(w, fields.w, x)
    return replace(fields, w=w, sigma=transform(fields.sigma.real)
                   + 1j*transform(fields.sigma.imag))


@lru_cache(maxsize=4)
def weights(step):
    import ipt

    return ipt.fermi(grid(step), BETA) * step


def solve_lattice(model, lattice, f):
    hf = model.w*f.vc + 7*model.u*f.vf/8
    hc = model.w*f.vf + model.v*f.vc
    gf, gc = lattice.green(f.w+f.mu-hf-f.sigma, f.w+f.mu-hc+1j)
    af, ac = -4*gf.imag/np.pi, -8*gc.imag/np.pi
    fd = weights(f.w[1]-f.w[0])
    nf = float(af @ fd)/4
    nc = float(ac @ fd)+8/(np.pi*f.w[-1])
    return gf, af, ac, nf, 2*nc-8, 8*nf+2*nc-12


def charge_root(model, lattice, f):
    def residual(mu):
        return solve_lattice(model, lattice, replace(f, mu=mu))[-1]-TARGET

    r0 = residual(f.mu)
    if abs(r0) < 1.e-10:
        return f
    for dx in .125*2.**np.arange(9):
        other = f.mu - np.sign(r0)*dx
        if residual(other)*r0 <= 0:
            mu = brentq(residual, *sorted((f.mu, other)), xtol=1.e-10)
            if abs(residual(mu)) < 1.e-8:
                return replace(f, mu=mu)
    raise ValueError(f"Charge root near {f.mu:.6f} is unresolved")


@lru_cache(maxsize=4)
def response(step):
    from science_ipt_stm import kernel

    return kernel(step, 11.6, 1.)


def profile(w, af):
    step = w[1]-w[0]
    k = response(step)
    a = np.searchsorted(w, OBS_GRID)
    pad = len(k)//2
    return fftconvolve(af[a[0]-pad:a[-1]+pad+1], k, mode="valid")[a-a[0]]


def mass(y):
    m = (y[:-1]+y[1:])/8
    return m/m.sum()


def transport(a, b):
    return .25*np.abs(np.cumsum(mass(a)-mass(b))[:-1]).sum()


def features(y):
    m = mass(y)
    mid = (OBS_GRID[:-1]+OBS_GRID[1:])/2
    q10, q90 = np.interp([.1, .9], np.r_[0., np.cumsum(m)], OBS_GRID)
    return dict(peak=float(OBS_GRID[np.argmax(y)]), centroid=float(m @ mid),
                width=float(q90-q10), central=float(m[abs(mid)<2].sum()),
                positive=float(m[mid>0].sum()), area=float(np.trapezoid(y, OBS_GRID)))


def phase_check(model, fields, gf, mt):
    import ipt

    base = 1/gf-fields.mu+7*model.u*fields.vf/8+fields.sigma
    bath = np.maximum(-np.imag(1/(base+mt))/np.pi, 0.)
    stride = round(.25/(fields.w[1]-fields.w[0]))
    phase = []
    for i in range(stride):
        w, a = fields.w[i::stride], bath[i::stride]
        weight = float(np.trapezoid(a, w))
        phase.append([weight, float(ipt.occupation(a, w, BETA)/weight)])
    peak = int(bath.argmax())
    left = np.flatnonzero(bath[:peak] < bath[peak]/2)
    right = np.flatnonzero(bath[peak:] < bath[peak]/2)
    width = None
    if len(left) and len(right):
        i, j = int(left[-1]), peak+int(right[0])
        low = np.interp(bath[peak]/2, bath[i:i+2], fields.w[i:i+2])
        high = np.interp(bath[peak]/2, bath[j-1:j+1][::-1], fields.w[j-1:j+1][::-1])
        width = float(high-low)
    weight = float(np.trapezoid(bath, fields.w))
    return dict(peak=float(fields.w[peak]), width=width,
                weight=weight, occupation=float(ipt.occupation(bath, fields.w, BETA)/weight),
                high=float(bath[peak]), phases=phase)


def update(model, f, result, *, target=None, mt_test=None):
    import ipt

    gf, _, _, nf, _, _ = result
    if target is None:
        target = nf
    base = 1/gf-f.mu+7*model.u*f.vf/8+f.sigma

    def bath(mt):
        return np.maximum(-np.imag(1/(base+mt))/np.pi, 0.)

    def moments(rho):
        m = np.trapezoid(rho, f.w)
        return m, ipt.occupation(rho, f.w, BETA)/m

    mt = ipt.fix_mutilde(base, f.w, BETA, target)
    rho = bath(mt)
    weight, n0 = moments(rho)
    pair = ipt.double_occ(target, f.sigma, gf, f.w, BETA, model.u, 8)
    s2 = ipt.sigma2(rho, f.w, BETA, model.u, 8)
    b = ipt.b_func(f.w, f.mu, mt, n0, BETA, model.u, 8, ETA)
    den = 1-b*s2
    sig = ipt.a_coeff(target, pair, n0, 8)*s2/den
    sig.imag = np.minimum(sig.imag, -1.e-6)
    index = np.argmin(abs(den))
    mask = abs(f.w) <= 36.
    return sig, dict(ds=float(abs(sig-f.sigma).max()/abs(sig).max()), mt=float(mt),
                     nn=float(pair), weight=float(weight), den_min=float(abs(den[index])),
                     den_at=float(f.w[index]), s2_max_central=float(abs(s2[mask]).max()),
                     bath_defect=None if mt_test is None else float(moments(bath(mt_test))[1]-target))


def read_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def check_file(path, hashes, expected=None):
    hashes[str(path)] = digest(path)
    if expected is not None and hashes[str(path)] != expected:
        raise ValueError(f"Changed input {path}")


def load(root, name, level, row, manifest, hashes):
    key = f"nu_{TARGET:+.2f}.npz"
    if level == "cpu":
        folder, = [p/name for p in sorted(root.glob("cpu[0-4]")) if (p/name).is_dir()]
    else:
        folder = root/"sampling_eighth"/name
    for key_file in ("replay.csv", "params.json", "status.json"):
        path = folder/key_file
        check_file(path, hashes, manifest[str(path)])
    status = read_json(folder/"status.json")
    replay, = [r for r in read_csv(folder/"replay.csv") if float(r["nu"]) == TARGET]
    for label in ("mu", "nf", "ds", "verified"):
        if replay[label] != row[label] and label == "verified":
            raise ValueError(f"Replay flag differs for {folder}")
        if label != "verified" and abs(float(replay[label])-float(row[label])) > 1.e-12:
            raise ValueError(f"Replay value differs for {folder}: {label}")
    if level == "cpu":
        path = folder/level/key
        check_file(path, hashes, status["hashes"][key])
        with np.load(path, allow_pickle=False) as z:
            if (z["terms"].tolist() != ["lmf"] or
                    [float(z[x]) for x in ("T", "sample_len", "eta", "eta_s", "gamma_c")]
                    != [11.6, 6., ETA, 0., 1.] or
                    str(z["params_json"]) != (folder/"params.json").read_text()):
                raise ValueError(f"CPU configuration changed: {path}")
            w, sig, dm = z["w"], z["sig"], z["dm"]
            gloc = z["Gloc"].imag
            af, ac = -gloc[:, 8:].sum(1)/np.pi, -gloc[:, :8].sum(1)/np.pi
    else:
        path = folder/"states.npz"
        check_file(path, hashes, status["saved"])
        with np.load(path, allow_pickle=False) as z:
            i = int(replay["index"])
            w, sig, dm = z["w"], z["sigma"][i], z["dm"][i]
            af, ac = z["af"][i], z["ac"][i]
            if z["nu"][i] != TARGET:
                raise ValueError(f"Wrong indexed state: {path}")
    if not np.array_equal(w, grid(STEPS[level])):
        raise ValueError(f"Wrong frequency grid at {path}")
    vf, vc = 2*dm[8:, 8:].trace().real-4, 2*dm[:8, :8].trace().real-8
    return Fields(w, sig, float(row["mu"]), vf, vc), af, ac, float(replay["mt"])


def iterate(model, lattice, fields, obs, mix=.3, maxit=160):
    history = []
    for _ in range(maxit):
        fields = charge_root(model, lattice, fields)
        result = solve_lattice(model, lattice, fields)
        sig, diag = update(model, fields, result)
        vf, vc = 8*result[3]-4, result[4]
        dd = max(abs(vf-fields.vf)/8, abs(vc-fields.vc)/16)
        out = profile(fields.w, result[1])
        history.append(dict(mu=fields.mu, vf=fields.vf, vc=fields.vc,
                            ds=diag["ds"], dd=dd, charge=float(result[-1]-TARGET),
                            to_cpu=transport(out, obs["cpu"]),
                            to_eighth=transport(out, obs["eighth"])))
        if diag["ds"] < .005 and dd < .0005:
            return dict(converged=True, last=history[-1], history=history)
        fields = replace(fields, sigma=(1-mix)*fields.sigma+mix*sig,
                         vf=(1-mix)*fields.vf+mix*vf, vc=(1-mix)*fields.vc+mix*vc)
    return dict(converged=False, last=history[-1], history=history)


def compare_states(model, states, ref_w1, detail=False, restart=False):
    lat = Lattice.build(model, 6)
    obs = {k: profile(f.w, af) for k, (f, af, _, _) in states.items()}
    w1 = transport(obs["cpu"], obs["eighth"])
    if abs(w1-ref_w1) > 1.e-9:
        raise ValueError(f"Recomputed transport differs: {w1} vs {ref_w1}")
    records = {"w1": w1, "peaks": {key: features(s) for key, s in obs.items()}, "directions": {}}
    for level, dest in (("cpu", "eighth"), ("eighth", "cpu")):
        f, af, ac, old_mt = states[level]
        n = solve_lattice(model, lat, f)
        if max(abs(n[1]-af).max(), abs(n[2]-ac).max()) > 1.e-8:
            raise ValueError(f"Frozen lattice does not reproduce {level}")
        native_sig, native_diag = update(model, f, n)
        cross = move(f, states[dest][0].w)
        xn = solve_lattice(model, lat, cross)
        frozen_sig, frozen_diag = update(model, cross, xn, target=n[3], mt_test=old_mt)
        common = f.w if len(f.w) < len(cross.w) else cross.w
        coarse = lambda f, src, s: move(replace(f, w=src, sigma=s), common).sigma
        update_change = abs(coarse(f, f.w, native_sig)-coarse(cross, cross.w, frozen_sig)).max()
        r = dict(native_charge=float(n[-1]-TARGET), native=native_diag,
                 frozen_charge=float(xn[-1]-TARGET), frozen_nf_delta=float(xn[3]-n[3]),
                 fixed_fields_w1=transport(profile(cross.w, xn[1]), obs[level]),
                 frozen=frozen_diag, update_change=float(update_change),
                 update_relative=float(update_change/abs(native_sig).max()),
                 mu=f.mu, vf=f.vf, vc=f.vc)
        records["directions"][level] = r
        fixed = charge_root(model, lat, cross)
        xp = solve_lattice(model, lat, fixed)
        new_sig, diag = update(model, fixed, xp)
        r.update(mu_correction=fixed.mu-f.mu, retargeted=diag,
                 cross_w1=transport(profile(fixed.w, xp[1]), obs[dest]))
        if level == "cpu" or detail:
            variants = {}
            for mix in (.3, 1.):
                corrected = replace(fixed, sigma=fixed.sigma+mix*(new_sig-fixed.sigma),
                                    vf=fixed.vf+mix*(8*xp[3]-4-fixed.vf),
                                    vc=fixed.vc+mix*(xp[4]-fixed.vc))
                done = charge_root(model, lat, corrected)
                result = solve_lattice(model, lat, done)
                spectrum = profile(done.w, result[1])
                variants[str(mix)] = dict(w1=transport(spectrum, obs[dest]), mu=done.mu,
                                          vf=done.vf, profile=features(spectrum))
            r["one_step"] = variants
        if detail:
            linear = move(f, cross.w, "linear")
            final = solve_lattice(model, lat, charge_root(model, lat, linear))
            r["linear_w1"] = transport(profile(cross.w, final[1]), obs[dest])
            fine, fine_g = (cross, xn[0]) if level == "cpu" else (f, n[0])
            r["phase_check"] = phase_check(model, fine, fine_g, old_mt)
            # A local charge response centered on the archived chemical potential.
            r["charge_probe"] = [
                [float(dmu), float(solve_lattice(model, lat, replace(f, mu=f.mu+dmu))[-1]-TARGET),
                 float(solve_lattice(model, lat, replace(cross, mu=f.mu+dmu))[-1]-TARGET)]
                for dmu in np.arange(-2, 2.001, .125)]
        if restart:
            r["restart"] = iterate(model, lat, cross, obs)
    if detail:
        cpu = move(states["cpu"][0], states["eighth"][0].w)
        fine = states["eighth"][0]
        records["swaps"] = {}
        for k, x in (("fine_sigma", replace(cpu, sigma=fine.sigma)),
                     ("fine_static", replace(cpu, vf=fine.vf, vc=fine.vc))):
            done = charge_root(model, lat, x)
            p = profile(done.w, solve_lattice(model, lat, done)[1])
            records["swaps"][k] = dict(mu=done.mu, to_eighth=transport(p, obs["eighth"]),
                                        to_cpu=transport(p, obs["cpu"]), **features(p))
    return records


def evaluate_detectors(records):
    def score(r, fn):
        return fn(r["directions"]["cpu"])

    result = {}
    for key, threshold, fn in (
        ("d_charge", .001, lambda x: abs(x["frozen_charge"])),
        ("d_weiss", .0001, lambda x: abs(x["frozen"]["bath_defect"])),
        ("native_weiss_weight", .001, lambda x: abs(x["native"]["weight"]-1.)),
        ("d_update", .005, lambda x: x["update_relative"]),
        ("d_mu", .5*FWHM, lambda x: abs(x["mu_correction"])),
        ("d_readout", .25*FWHM, lambda x: x["fixed_fields_w1"]),
    ):
        y = np.array([r["w1"] > FWHM for r in records])
        x = np.array([score(r, fn) for r in records])
        n, k = len(y), int(y.sum())
        alarm = x > threshold
        result[key] = dict(threshold=threshold, tp=int((alarm & y).sum()), alerts=int(alarm.sum()),
                           events=k, auc=float((rankdata(x)[y].sum()-k*(k+1)/2)/(k*(n-k))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--sentinels-only", action="store_true")
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    root = args.root
    atlas, impact = root/"resolution_full02", root/"impact_all"
    declared = read_json(atlas/"results.json")
    hashes = {}
    for path, expect in ((atlas/"states.csv", declared["states.csv"]),
                         (atlas/"inputs.json", declared["inputs.json"]),
                         (impact/"states.csv", None)):
        check_file(path, hashes, expect)
    manifest = read_json(atlas/"inputs.json")
    left = {(r["model"], r["level"]): r for r in read_csv(atlas/"states.csv")
            if float(r["nu"]) == TARGET and r["level"] in STEPS}
    pairs = {r["model"]: r for r in read_csv(impact/"states.csv")
             if (r["setting"], r["left"], r["right"], float(r["nu"]))
             == ("primary", "cpu", "eighth", TARGET) and r["verified"] == "True"}
    if len(left) != 172 or not all(
            abs(float(r["resolution"])-FWHM) < 1.e-12
            and all(left[name, k]["verified"] == "True" for k in STEPS) for name, r in pairs.items()):
        raise ValueError("Input coverage or validity changed")
    ordered = sorted(pairs, key=lambda name: float(pairs[name]["transport"]))
    names = [ordered[-1], ordered[0]]
    if not args.sentinels_only:
        names += [name for name in ordered[1:-1]]
    args.out.mkdir(parents=True)
    records = []
    for name in names:
        states = {k: load(root, name, k, left[name, k], manifest, hashes) for k in STEPS}
        p = Model.from_params(read_json(root/"sampling_eighth"/name/"params.json")["thf"])
        detail = name in {ordered[0], ordered[-1]}
        result = compare_states(p, states, float(pairs[name]["transport"]), detail,
                                restart=detail and args.restart)
        records.append(dict(model=name, **result))
        with (args.out/"progress.jsonl").open("a") as target:
            print(json.dumps(records[-1], allow_nan=False), file=target)
    files = [
        Path(__file__).resolve().relative_to(Path.cwd()),
        Path("external/tbg-ipt/src/ipt.py"),
        Path("external/tbg-ipt/src/lattice.py"),
        Path("src/cascade_science/thf_reference.py"),
        Path("scripts/science_ipt_stm.py"),
    ]
    for path in files:
        check_file(path, hashes)
    summary = dict(records=records, paired=len(pairs), total=86, fwhm=FWHM,
                   detectors=None if args.sentinels_only else evaluate_detectors(records),
                   sha256=hashes)
    (args.out/"results.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
