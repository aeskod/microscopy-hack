"""Compare saved CPU, CUDA and hybrid states, retaining failures and all nominal keys."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

from cascade_science.ipt_reference import pair_min
from cascade_science.thf_reference import Lattice, Model
if __package__:
    from .science_ipt_runs import KB, ORIGINAL, data_path, digest, json_dump, prepare
else:
    from science_ipt_runs import KB, ORIGINAL, data_path, digest, json_dump, prepare


STEPS = dict(cpu=(.25, .25), fp64=(.25, .25), hybrid=(.25, .25), half=(.125, .25),
             quarter=(.0625, .25), eighth=(.03125, .25), reduced=(.03125, .125),
             sixteenth=(.015625, .125), narrow=(.015625, .0625))
PAIRS = (("cpu", "fp64"), ("cpu", "hybrid"), ("fp64", "hybrid"),
         ("hybrid", "half"), ("half", "quarter"), ("quarter", "eighth"),
         ("eighth", "reduced"), ("reduced", "sixteenth"), ("sixteenth", "narrow"),
         ("cpu", "eighth"), ("fp64", "eighth"), ("hybrid", "eighth"))
TOL = dict(ds=.005, dd=.0005, charge_error=.0001)
BETA = 1/(11.6*KB)
ENERGIES = (-60, -20, 0, 20, 60)
SIZES = (6, 12, 24, 48, 96, 192)
GRID = tuple(i/10 for i in range(41))
RUN = "scripts/science_ipt_runs.py"
CUDA = "scripts/science_ipt_cuda_atlas.py"
CPU = "scripts/science_ipt_cpu_atlas.py"
SAMPLING = "scripts/science_ipt_sampling.py"
# Audited historical launchers. Never allow these substitutions in the solver or replay.
VERSIONS = {
    RUN: ("29d850e5f7fb5829d075ae9fd094829371d265b4fdc9f93c572fca5f846c3ab3",
          "8d47cd7ebca118abb02abb97a822c394ce53210e82a62d3afe575f1d267316e3",
          "99543ad68251e86b16d13cf9809c721046299ac2c298e67e0699a028455c6ff8"),
    SAMPLING: ("9d3ee118fbfe1a7c092aad49708fc6b432b0d01ac8374d21bd092b7626c35f04",
               "0a9e9321e2b2a494767f6fff259ac43bd165cf5e45ffa8dfeb65530a836a2bc8"),
    CUDA: ("15093383e800f5bafd338556fc46f36bdb5883af61e6269a58423959ff322bd0",
           "dff1e4d2bb2846fb2808bf8049de2a28ac0c224313333679316840e6f73c43d8"),
}


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def checked_source(old, current, level):
    """Accept only the known wrappers for the series that actually used them."""
    common = {"scripts/science_ipt_replay.py", "scripts/science_ipt_weights.py",
              "src/cascade_science/ipt_reference.py", "src/cascade_science/thf_reference.py"}
    prefixes = ("external/tbg-ipt/src/",)
    allowed = {RUN: {1}}
    if level == "cpu":
        common.add(CPU)
    else:
        common.add("scripts/simulate_gpu.py")
        prefixes += ("src/ipt_gpu/",)
        if level == "fp64":
            allowed = {RUN: {2}, CUDA: {1}}
        else:
            common.add(CUDA)
            allowed = {RUN: {1} if level == "quarter" else set(),
                       SAMPLING: {1} if level in ("quarter", "eighth", "reduced") else set()}
    common.update(k for k in old.keys() | current.keys() if k.startswith(prefixes))
    require(all(k in old and old[k] == current.get(k) for k in common), "Solver or replay changed")
    for k, variants in allowed.items():
        if old[k] != current[k]:
            require(current[k] == VERSIONS[k][0] and old[k] in {VERSIONS[k][i] for i in variants}, k)


def read_json(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, records):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for r in records for k in r))
        writer.writeheader()
        writer.writerows(records)


def unique(records):
    data = {}
    for r in records:
        nu = float(r["nu"])
        require(nu in GRID and nu not in data, f"Duplicate or invalid filling {nu}")
        data[nu] = r
    return data


def locate(root, current, inputs):
    """Resolve CPU partitions and CUDA continuation without merging partial directories."""
    models = current["settings"]["models"]
    settings = dict(seed=1, retries=[1001, 1002], extra=[2000, 2001], grid=[0., 4., .1])

    def run(path, level):
        manifest = path/"run.json"
        inputs[str(manifest)] = digest(manifest)
        old = read_json(manifest)
        for key in ("uv_lock", "data", "numpy", "scipy", "python"):
            require(old[key] == current[key], f"{manifest}: changed {key}")
        checked_source(old["source"], current["source"], level)
        s = old["settings"].copy()
        hashes = s.pop("hashes")
        expected = settings.copy()
        if level == "cpu":
            expected.update(chunks=8, omp_thread_limit=1, parts=[], workers=s["workers"])
            require(hashes and all(models.get(k) == v for k, v in hashes.items()), path)
        elif level == "fp64":
            expected.update(modes=["fp64", "mixed", "accelerated"])
            require(hashes == {k+".npz": v for k, v in models.items()}, path)
        else:
            h, eta = STEPS[level]
            expected.update(step=h, eta=eta, hybrid=True)
            require(hashes == models, path)
        require(expected == s, f"{path}: changed settings")
        return hashes

    paths = defaultdict(dict)
    for i in range(5):
        folder = root/f"cpu{i}"
        for model in run(folder, "cpu"):
            require("cpu" not in paths[model], "Overlapping CPU shards")
            paths[model]["cpu"] = folder/model
    require(paths.keys() == models.keys(), "Incomplete CPU shards")
    first, last = root/"cuda", root/"cuda2"
    run(first, "fp64")
    if not last.exists():
        last = first
    else:
        run(last, "fp64")
    for file in ("carried.json", "failed.json", "replay.csv"):
        inputs[str(last/file)] = digest(last/file)
    carried = read_json(last/"carried.json")
    require(not read_json(last/"failed.json") and carried.keys() <= models.keys(), last)
    joint = defaultdict(list)
    for r in rows(last/"replay.csv"):
        if r["mode"] == "fp64":
            joint[r["model"]].append(r)
    require(joint.keys() == models.keys(), "Incomplete FP64 table")
    for name in models:
        folder = (first if name in carried else last)/name
        if name in carried:
            require(digest(folder/"replay.csv") == carried[name]["sha256"], folder)
        if first != last:
            require(((first/name/"status.json").is_file() == (name in carried)) and
                    ((last/name/"status.json").is_file() == (name not in carried)), name)
        require(joint[name] == [r for r in rows(folder/"replay.csv") if r["mode"] == "fp64"], folder)
        paths[name]["fp64"] = folder
    for level in list(STEPS)[2:]:
        folder = root/("sampling_"+level)
        run(folder, level)
        for name in models:
            paths[name][level] = folder/name
    return paths


@dataclass
class State:
    w: np.ndarray
    af: np.ndarray
    ac: np.ndarray
    sigma: np.ndarray
    dm: np.ndarray


def impurity(z, row, state):
    """Check dSigma directly on saved Gf, using the replay's auxiliary chemical potential."""
    import ipt
    w, s, g = state.w, state.sigma, z["Gf"]
    beta, u, mu, eta = (float(z[k]) for k in ("beta", "U", "mu", "eta"))
    mt, n = float(row["mt"]), float(row["nf"])
    n_in = state.dm[8:, 8:].trace().real/4
    bath = np.maximum(-(1/(1/g-mu+7*u*(n_in-.5)+s+mt)).imag/np.pi, 0)
    n0 = ipt.occupation(bath, w, beta)/np.trapezoid(bath, w)
    d = ipt.double_occ(n, s, g, w, beta, u, 8)
    s2 = ipt.sigma2(bath, w, beta, u, 8)
    new = ipt.a_coeff(n, d, n0, 8)*s2/(1-ipt.b_func(w, mu, mt, n0, beta, u, 8, eta)*s2)
    new = new.real+1j*np.minimum(new.imag, -1.e-6)
    ds = abs(new-s).max()/max(abs(new).max(), 1.e-9)
    require(abs(ds-float(row["ds"])) < 1.e-6 and abs(n0-n) < 1.e-6
            and abs(d-float(row["pair"])) < 1.e-8 and (ds < TOL["ds"]) == (float(row["ds"]) < TOL["ds"]),
            f"Disagreement on saved Gf at {row['model']}, {row['nu']}")
    row.update(ds_check=abs(ds-float(row["ds"])), bath_check=abs(n0-n), pair_check=abs(d-float(row["pair"])))


def checkpoint(path, params, level, row):
    with np.load(path, allow_pickle=False) as z:
        require(str(z["params_json"]) == params and z["terms"].tolist() == ["lmf"]
                and [float(z[k]) for k in ("T", "sample_len", "eta", "eta_s", "gamma_c")]
                == [11.6, 6., .25, 0., 1.], path)
        hist = z["hist"]
        declared = bool(z["converged"])
        require(declared == (hist[-1, 7] < TOL["ds"] and hist[-1, 8] < TOL["dd"]), path)
        if row is None:
            return None
        valid = declared and abs(float(z["nu"])-float(row["nu"])) < TOL["charge_error"]
        require(str(declared) == row["declared"] and str(valid) == row["valid"]
                and float(z["mu"]) == float(row["mu"]) and level == row["mode"], path)
        row.update(iterations=len(hist), attempt=str(z["seed_from"]) if "seed_from" in z
                   else str(z["attempt"]), old_ds=hist[-1, 7], old_dd=hist[-1, 8])
        g = z["Gloc"]
        state = State(z["w"], -g[:, 8:].imag.sum(1)/np.pi, -g[:, :8].imag.sum(1)/np.pi,
                      z["sig"], z["dm"])
        impurity(z, row, state)
        return state


def load(folder, level, params, archive, sha, inputs):
    for file in ("source.json", "params.json", "status.json", "replay.csv"):
        inputs[str(folder/file)] = digest(folder/file)
    require((folder/"params.json").read_text() == params
            and read_json(folder/"source.json") == {folder.name+".npz": sha}, folder)
    status = read_json(folder/"status.json")
    if level == "fp64":
        status = status["fp64"]
    if level == "cpu":
        require(status["chunks"] == 8, folder)
    table = unique(r for r in rows(folder/"replay.csv") if r.get("mode", level) == level)
    failures = unique(status["failures"])
    require(not table.keys() & failures.keys() and table.keys() | failures.keys() == set(GRID), folder)
    for nu, r in table.items():
        require(r["model"] == folder.name and r["released"] == str(nu in archive), folder)
    hashes = status.get("hashes", status.get("source"))
    keys = {f"nu_{nu:+.2f}.npz": nu for nu in GRID}
    require(hashes.keys() <= keys.keys() and table.keys() <= {keys[k] for k in hashes}, folder)
    if level in ("cpu", "fp64"):
        require({p.name for p in (folder/level).glob("nu_*.npz")} == hashes.keys(), folder)
        states = {}
        for file, expected in hashes.items():
            path, nu = folder/level/file, keys[file]
            require(digest(path) == expected, path)
            state = checkpoint(path, params, level, table.get(nu))
            if state is not None:
                states[nu] = state
    else:
        path = folder/"states.npz"
        require(digest(path) == status["saved"], path)
        with np.load(path, allow_pickle=False) as z:
            w, nu_grid, af, ac, sigma, dm = (z[k] for k in ("w", "nu", "af", "ac", "sigma", "dm"))
        require(list(nu_grid) == list(table) and all(len(x) == len(table) for x in (af, ac, sigma, dm)),
                path)
        states = {}
        for i, (nu, row) in enumerate(table.items()):
            require(int(row["index"]) == i, path)
            states[nu] = State(w, af[i], ac[i], sigma[i], dm[i])
    if level != "cpu":
        code = 2 if len(hashes) < len(GRID) else int(bool(failures) or
                any(r["valid"] != "True" for r in table.values()))
        require(status["code"] == code, folder)
    for nu, r in failures.items():
        require(r["error"] != "Wrong grid or model", folder)
        r["status"] = "replay_error" if f"nu_{nu:+.2f}.npz" in hashes else "missing"
    return table | failures, states


def relative(a, b):
    denom = np.linalg.norm(b)
    require(np.isfinite(denom) and denom > 0, "Undefined relative error")
    return float(np.linalg.norm(a-b)/denom)


def classify(row, attained):
    declared = row["declared"] == "True"
    valid = declared and abs(attained-float(row["nu"])) < TOL["charge_error"]
    size = max(float(row[k])/tol for k, tol in TOL.items())
    verified = valid and size < 1
    require(row["declared"] in ("True", "False") and row["valid"] == str(valid)
            and row["verified"] == str(verified), f"Inconsistent flags at {row['nu']}")
    status = ("unconverged" if not declared else "wrong_charge" if not valid else
              "residual" if not verified else "verified")
    return dict(status=status, declared=declared, valid=valid, verified=verified, ratio=size)


def audit(r, state, level, p, ref):
    """Check the replay against native spectra, including the charge convention of lattice.py."""
    w, f, c, s, dm = state.w, state.af, state.ac, state.sigma, state.dm
    h = STEPS[level][0]
    require(np.array_equal(w, np.arange(-300, 300+h, h)) and f.shape == c.shape == s.shape == w.shape
            and dm.shape == (12, 12) and all(np.isfinite(x).all() for x in (f, c, s, dm)), level)
    vals = {k: float(r[k]) for k in ("mu", "mu_f", "mu_c", "nf", "pair", "margin", "weight",
            "c_weight", "sigma0_re", "sigma0_im", "midpoint", "reference_green", *TOL)}
    require(np.isfinite(list(vals.values())).all() and min(vals[k] for k in TOL) >= 0, level)
    fd = .5*(1-np.tanh(.5*BETA*w))
    n = h*(fd @ f)/4
    attained = 8*n + 2*h*(fd @ c) + 16/(np.pi*w[-1]) - 12
    nf_in = dm[8:, 8:].trace().real/4
    vf, vc = 8*nf_in-4, 2*dm[:8, :8].trace().real-8
    first = np.trapezoid((-s.imag/np.pi)/(1j*np.pi/BETA-w), w)
    observed = dict(nf=n, weight=np.trapezoid(f, w)/4, c_weight=np.trapezoid(c, w)/8,
                    charge_error=abs(attained-float(r["nu"])), margin=vals["pair"]-pair_min(n),
                    mu_c=vals["mu"]-p.w*vf-p.v*vc, mu_f=vals["mu"]-p.w*vc,
                    sigma0_re=first.real, sigma0_im=first.imag,
                    midpoint=BETA/np.pi*np.trapezoid(f/(8*np.cosh(.5*BETA*w)), w))
    delta = max(abs(v-vals[k]) for k, v in observed.items())
    require(delta < 1.e-8, f"Replay disagrees with saved observables at {level}, {r['nu']}: {delta}")
    vals.update(classify(r, float(attained)), attained=attained, nf_in=nf_in, check=delta,
                negative=vals["margin"] < -1.e-5, mass_error=abs(vals["weight"]-1))
    if ref is not None:
        stride = int(.25/h)
        ef, ec = relative(f[::stride], ref["af"]), relative(c[::stride], ref["ac"])
        require(max(abs(ef-float(r["af_delta"])), abs(ec-float(r["ac_delta"]))) < 1.e-9, level)
        vals.update(archive_f=ef, archive_c=ec, archive=max(ef, ec),
                    archive_mu=abs(vals["mu"]-ref["mu"]), archive_nf=abs(nf_in-ref["nf"]),
                    archive_sigma=relative(s[::stride], ref["sigma"]))
    for k in ("iterations", "attempt", "old_ds", "old_dd", "ds_check", "bath_check", "pair_check"):
        if k in r:
            vals[k] = r[k]
    return vals


def compare(a, b, x, y):
    """Directed error relative to the right-hand state. No extrapolation or guessed points."""
    stride = round((a.w[1]-a.w[0])/(b.w[1]-b.w[0]))
    require(stride >= 1 and np.array_equal(a.w, b.w[::stride]), "Non-nested grids")
    ef, ec = relative(a.af, b.af[::stride]), relative(a.ac, b.ac[::stride])
    nf, nc = ef, ec
    if stride > 1:
        nf = relative(np.interp(b.w, a.w, a.af), b.af)
        nc = relative(np.interp(b.w, a.w, a.ac), b.ac)
    sigma = b.sigma[::stride]
    ds = abs(a.sigma-sigma).max()/max(abs(sigma).max(), 1.e-9)
    dd = abs(a.dm-b.dm).max()
    mu = abs(x["mu"]-y["mu"])
    delta0 = complex(x["sigma0_re"]-y["sigma0_re"], x["sigma0_im"]-y["sigma0_im"])
    return dict(f=ef, c=ec, common=max(ef, ec), native_f=nf, native_c=nc, native=max(nf, nc),
                delta_sigma=ds, delta_dm=dd, delta_mu=mu, delta_nf=abs(x["nf"]-y["nf"]),
                delta_pair=abs(x["pair"]-y["pair"]), delta_midpoint=abs(x["midpoint"]-y["midpoint"]),
                delta_sigma0=abs(delta0), both_negative=x["negative"] and y["negative"],
                negative_flip=x["negative"] != y["negative"],
                close=bool(mu <= .01 and ds < TOL["ds"] and dd < TOL["dd"]))


def phases(w, f, c, stride):
    """Shift the grid at fixed spectral samples. The disjoint rules cover [-W,W)."""
    h = w[1]-w[0]
    require((len(w)-1) % stride == 0, "Phase grids do not partition the fine grid")
    occupied = (f+c)*(1-np.tanh(.5*BETA*w))
    def error(a):
        values = stride*h*a[:-1].reshape(-1, stride).sum(0)
        baseline = h*a[:-1].sum()
        require(abs(values.mean()-baseline) < 1.e-10, "Phase identity")
        return max(abs(values-baseline))
    return dict(step=h*stride, charge=error(occupied), mass=error(f/4),
                aligned=abs(h*(stride*occupied[::stride].sum()-occupied.sum())))


def spatial(p, data, states):
    """Vary only k integration at five real energies on the actual fixed eighth-grid state."""
    keys = [nu for nu, x in data.items() if x["released"] and x["verified"]]
    indices = np.searchsorted(states[keys[0]].w, ENERGIES)
    zf, zc, saved = [], [], []
    for nu in keys:
        r, s = data[nu], states[nu]
        require(np.array_equal(s.w[indices], ENERGIES), "Missing spatial probes")
        zf.extend(s.w[indices]+r["mu_f"]-7*p.u*(r["nf_in"]-.5)-s.sigma[indices])
        zc.extend(s.w[indices]+r["mu_c"]+1j)
        saved.append(np.stack((s.af[indices], s.ac[indices]), axis=1))
    previous = None
    for length in SIZES:
        lat = Lattice.build(p, length)
        g = np.column_stack(lat.green(np.array(zf), np.array(zc))).reshape(len(keys), -1, 2)
        a = -g.imag*np.array([4., 8.])/np.pi
        require(np.isfinite(g).all(), "Nonfinite probe")
        if previous is None:
            require(np.max(abs(a-saved)) < 1.e-8, "Independent probes disagree at L=6")
            initial = a
        else:
            for nu, old, new, base in zip(keys, previous, a, initial, strict=True):
                yield dict(model=data[nu]["model"], nu=nu, length=length,
                           f=max(abs(new[:, 0]-old[:, 0])), c=max(abs(new[:, 1]-old[:, 1])),
                           from6_f=max(abs(new[:, 0]-base[:, 0])), from6_c=max(abs(new[:, 1]-base[:, 1])))
        previous = a


def analyze(path, folders, sha, inputs):
    with np.load(path, allow_pickle=False) as z:
        params = str(z["params_json"])
        p = Model.from_params(json.loads(params)["thf"])
        fillings = np.round(z["nu"], 1)
        require((np.abs(z["nu"]-fillings) < 1.e-4).all() and (np.diff(fillings) > 0).all()
                and set(fillings) <= set(GRID) and np.array_equal(z["w"], np.arange(-1200, 1201)/4)
                and float(z["T_K"]) == 11.6 and "mean field lmf" in str(z["solver"]), path)
        ref = {nu: dict(af=f, ac=c, sigma=s, mu=m, nf=n) for nu, f, c, s, m, n in
               zip(fillings, z["A_f"], z["A_c"], z["sigma"], z["mu"], z["n_f"], strict=True)}
    data, raw = {}, {}
    for level in STEPS:
        records, raw[level] = load(folders[level], level, params, ref, sha, inputs)
        data[level] = {}
        for nu in GRID:
            row = dict(model=path.stem, nu=nu, released=nu in ref, level=level)
            r = records[nu]
            if nu in raw[level]:
                row.update(audit(r, raw[level][nu], level, p, ref.get(nu)))
            else:
                row.update(status=r["status"], error=r["error"], verified=False)
            data[level][nu] = row
    pairs, phase = [], []
    for nu in GRID:
        common = all(d[nu]["verified"] for d in data.values())
        for d in data.values():
            d[nu]["all_verified"] = common
        for left, right in PAIRS:
            x, y = data[left][nu], data[right][nu]
            row = dict(model=path.stem, nu=nu, released=nu in ref, left=left, right=right,
                       status_l=x["status"], status_r=y["status"], all_verified=common,
                       paired=x["verified"] and y["verified"])
            if row["paired"]:
                row.update(compare(raw[left][nu], raw[right][nu], x, y))
            pairs.append(row)
        if nu in ref and data["eighth"][nu]["verified"]:
            s = raw["eighth"][nu]
            for k in (8, 4, 2):
                phase.append(dict(model=path.stem, nu=nu, all_verified=common,
                                  **phases(s.w, s.af, s.ac, k)))
    probes = list(spatial(p, data["eighth"], raw["eighth"]))
    return [r for table in data.values() for r in table.values()], pairs, phase, probes


def quantiles(records, fields):
    values = {}
    for k in fields:
        v = [r[k] for r in records]
        if v:
            require(np.isfinite(v).all(), f"Nonfinite {k}")
            for q, x in zip(("median", "p95", "p99", "max"), np.quantile(v, [.5, .95, .99, 1]),
                            strict=True):
                values[k+"_"+q] = x
    return values


def summarize_states(records):
    counts = Counter(r["status"] for r in records)
    saved = [r for r in records if "ratio" in r]
    rejected = [r for r in records if r["status"] == "residual"]
    good = [r for r in records if r["verified"]]
    stats = dict(total=len(records), replayed=len(saved), missing=counts["missing"],
                 replay_error=counts["replay_error"], unconverged=counts["unconverged"],
                 declared=sum(r["declared"] for r in saved), wrong_charge=counts["wrong_charge"],
                 valid=sum(r["valid"] for r in saved), residual=len(rejected), verified=len(good),
                 within_10pct=sum(r["ratio"] <= 1.1 for r in rejected),
                 double=sum(r["ratio"] >= 2 for r in rejected),
                 tenfold=sum(r["ratio"] >= 10 for r in rejected),
                 negative=sum(r["negative"] for r in good),
                 mass_gt_01=sum(r["mass_error"] > .01 for r in good))
    stats.update({k+"_failed": sum(r[k] >= v for r in rejected) for k, v in TOL.items()})
    stats.update(quantiles(rejected, ["ratio"]), **quantiles(saved, ["check", "reference_green"]))
    if saved and "ds_check" in saved[0]:
        stats.update(quantiles(saved, ["ds_check", "bath_check", "pair_check"]))
    stats.update(quantiles(good, ["mass_error"]))
    if good and good[0]["released"]:
        stats.update(archive_5pct=sum(r["archive"] <= .05 for r in good),
                     negative_near=sum(r["archive"] <= .05 and r["negative"] for r in good),
                     **quantiles(good, ["archive", "archive_mu", "archive_nf", "archive_sigma"]))
    return stats


def summarize_pairs(records):
    good = [r for r in records if r["paired"]]
    return dict(total=len(records), paired=len(good),
                left_only=sum(r["status_l"] == "verified" and not r["paired"] for r in records),
                right_only=sum(r["status_r"] == "verified" and not r["paired"] for r in records),
                neither=sum("verified" not in (r["status_l"], r["status_r"]) for r in records),
                common_5pct=sum(r["common"] <= .05 for r in good),
                native_5pct=sum(r["native"] <= .05 for r in good),
                close=sum(r["close"] for r in good), both_negative=sum(r["both_negative"] for r in good),
                flip=sum(r["negative_flip"] for r in good), over_1mev=sum(r["delta_mu"] > 1 for r in good),
                **quantiles(good, ["common", "native", "f", "c", "delta_mu", "delta_dm",
                                   "delta_sigma", "delta_nf", "delta_pair", "delta_midpoint", "delta_sigma0"]))


def group(records, *fields):
    result = defaultdict(list)
    for r in records:
        result[tuple(r[k] for k in fields)].append(r)
    return result


def intersections(states, pairs):
    """Use complete cases for a fixed-denominator comparison across all nine sweeps."""
    comparisons = group(pairs, "model", "nu")
    for k, rows_ in group(states, "model", "nu").items():
        data = {r["level"]: r for r in rows_}
        edges = {(r["left"], r["right"]): r for r in comparisons[k]}
        require(len(rows_) == len(data) == len(STEPS) and set(edges) == set(PAIRS), k)
        good = {level for level, row in data.items() if row["verified"]}
        stock = edges["cpu", "fp64"]
        record = dict(model=k[0], nu=k[1], released=stock["released"], verified=len(good),
                      reached=" ".join(sorted(good)), either_stock=bool(good & {"cpu", "fp64"}),
                      both_stock=stock["paired"], both_fine={"sixteenth", "narrow"} <= good,
                      five_fine={"quarter", "eighth", "reduced", "sixteenth", "narrow"} <= good)
        if stock["paired"]:
            record.update(stock_error=stock["common"], stock_close=stock["close"])
        if len(good) == len(STEPS):
            margins = [r["margin"] for r in rows_]
            record.update(margin_min=min(margins), margin_max=max(margins),
                          all_negative=max(margins) < -1.e-5, any_negative=min(margins) < -1.e-5)
            for name, tests in (
                    ("fixed_eta", [("hybrid", "half"), ("half", "quarter"), ("quarter", "eighth")]),
                    ("late_h", [("quarter", "eighth"), ("reduced", "sixteenth")]),
                    ("eta", [("eighth", "reduced"), ("sixteenth", "narrow")])):
                record[name] = max(edges[e]["native"] for e in tests)
        yield record


def tables(out, states, pairs, phase, probes):
    for file, data in (("states", states), ("pairs", pairs), ("phases", phase), ("spatial", probes)):
        write(out/(file+".csv"), data)
    joint = list(intersections(states, pairs))
    write(out/"joint.csv", joint)
    complete = [r for r in joint if r["released"] and r["verified"] == len(STEPS)]
    cohorts = dict(complete=complete,
                   stock_near=[r for r in complete if r["stock_error"] <= .05],
                   stock_far=[r for r in complete if r["stock_error"] > .05],
                   stable=[r for r in complete if max(r["fixed_eta"], r["late_h"], r["eta"]) <= .05])
    write(out/"joint_summary.csv", [dict(cohort=name, count=len(v),
          fixed_eta_ok=sum(r["fixed_eta"] <= .05 for r in v), late_h_ok=sum(r["late_h"] <= .05 for r in v),
          eta_ok=sum(r["eta"] <= .05 for r in v), all_negative=sum(r["all_negative"] for r in v),
          any_negative=sum(r["any_negative"] for r in v),
          negative_maps=len({r["model"] for r in v if r["all_negative"]})) for name, v in cohorts.items()])
    for name, data, fields, summarize in (("states", states, ("level",), summarize_states),
                                          ("pairs", pairs, ("left", "right"), summarize_pairs)):
        counts, detail = [], []
        for key, entries in group(data, *fields).items():
            labels = dict(zip(fields, key, strict=True))
            public = [r for r in entries if r["released"]]
            require(len(public) == 3444 and len(entries) == 3526, "Incomplete atlas")
            for cohort, subset in (("archive", public), ("extra", [r for r in entries if not r["released"]]),
                                   ("common", [r for r in public if r["all_verified"]])):
                counts.append(dict(**labels, cohort=cohort, **summarize(subset)))
            for field in ("nu", "model"):
                for (value,), subset in group(public, field).items():
                    stats = summarize(subset)
                    detail.append(dict(**labels, by=field, value=value, **{k: v for k, v in stats.items()
                                       if not k.endswith(("_median", "_p95", "_p99", "_max"))}))
        write(out/(name+"_summary.csv"), counts)
        write(out/(name+"_groups.csv"), detail)
    write(out/"spatial_summary.csv", [dict(length=n, count=len(v),
          **quantiles(v, ["f", "c", "from6_f", "from6_c"])) for (n,), v in group(probes, "length").items()])
    comparison = {(r["model"], r["nu"]): r for r in pairs if r["left"] == "cpu" and r["right"] == "fp64"}
    shifts = []
    for (step,), subset in group(phase, "step").items():
        split = defaultdict(list)
        for r in subset:
            pair = comparison[r["model"], r["nu"]]
            split["all"].append(r)
            key = "unpaired" if not pair["paired"] else "within" if pair["common"] <= .05 else "outside"
            split[key].append(r)
        for key, rows_ in split.items():
            shifts.append(dict(step=step, cpu_gpu=key, count=len(rows_),
                               gt_tol=sum(r["charge"] >= TOL["charge_error"] for r in rows_),
                               gt_01=sum(r["charge"] >= .01 for r in rows_),
                               **quantiles(rows_, ["charge", "aligned", "mass"])))
    write(out/"phase_summary.csv", shifts)


def process(job):
    path, folders, sha = job
    if str(ORIGINAL) not in sys.path:
        sys.path.insert(0, str(ORIGINAL))
    inputs = {}
    return analyze(path, folders, sha, inputs), inputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
    a = ap.parse_args()
    paths = sorted((data_path()/"theory/ipt").glob("*.npz"))
    models = {path.stem: digest(path) for path in paths}
    require(len(models) == 86, "Expected 86 maps")
    prepare(a.out, models=models, steps=STEPS, comparisons=PAIRS, tolerances=TOL, probes=ENERGIES,
            sizes=SIZES, T=11.6, width=300., negative=-1.e-5, mu_tol=.01, spectrum_tol=.05,
            workers=a.workers, seed=None, quantiles=[.5, .95, .99, 1.])
    inputs = {}
    folders = locate(a.root, read_json(a.out/"run.json"), inputs)
    jobs = [(p, folders[p.stem], models[p.stem]) for p in paths]
    data = ([], [], [], [])
    with ProcessPoolExecutor(a.workers) as pool:
        for i, (batch, files) in enumerate(pool.map(process, jobs), 1):
            inputs.update(files)
            for target, part in zip(data, batch, strict=True):
                target.extend(part)
            print(i, paths[i-1].stem, "verified", sum(r["verified"] for r in batch[0]), flush=True)
    json_dump(a.out/"inputs.json", inputs)
    tables(a.out, *data)
    json_dump(a.out/"results.json", {p.name: digest(p) for p in sorted(a.out.iterdir())})


if __name__ == "__main__":
    main()
