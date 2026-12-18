"""Reconstruct the unexported lmf c shift. Predict held-out spectra and compare one step."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.optimize import least_squares

from cascade_science.ipt_reference import pair_min
from cascade_science.thf_reference import Lattice, Model
from science_ipt_replay import rel
from science_ipt_runs import CONTROL, ORIGINAL, ROOT, data_path, digest, json_dump, model_env, prepare
from science_ipt_weights import write_csv


def infer(w, sig, mu, nf, target, ac, p, lat, gamma=1.):
    """Only use every fourth c sample in 35 <= |w| <= 120 meV. All f data are held out."""
    train = (abs(w) >= 35) & (abs(w) <= 120) & (np.arange(len(w)) % 4 == 0)
    vf = 8*nf-4
    x = w[train]+mu
    f = x - 7*p.u*(nf-.5) - sig[train]
    c = x - p.w*vf + 1j*gamma

    def residual(vc):
        gc = lat.green(f-p.w*vc[0], c-p.v*vc[0])[1]
        return -gc.imag*(8/np.pi)-ac[train]
    start = target-vf
    fit = least_squares(residual, [start], gtol=1e-13, xtol=1e-14, ftol=1e-13, max_nfev=40)
    if not fit.success or np.linalg.norm(fit.jac) < 1e-5:
        raise ArithmeticError("Cannot determine the c shift")
    return float(fit.x[0]), train, np.linalg.norm(fit.fun)/np.linalg.norm(ac[train])


def one(z, j, p, lat, cpu, ref, gpu):
    from dmft_ipt import _ipt_consistent, mean_field_terms
    w, nf, mu, nu = (float(z[k][j]) if k != "w" else z[k] for k in ("w", "n_f", "mu", "nu"))
    af, ac, s = z["A_f"][j].astype(float), z["A_c"][j].astype(float), z["sigma"][j].astype(complex)
    target = float(round(nu, 1))
    vf = 8*nf-4
    vc, use, train_error = infer(w, s, mu, nf, target, ac, p, lat)
    dm = np.diag([.5+vc/16]*8 + [nf]*4).astype(complex)
    h = mean_field_terms({"up": dm, "down": dm}, "up")
    r = cpu.green_sum(mu, s, h, nf, full_c=True)
    c = -r["Gloc"][:, :8].imag.sum(axis=1)/np.pi
    f = -r["Gloc"][:, 8:].imag.sum(axis=1)/np.pi
    n = r["nf"]
    out = dict(nu=target, attained=nu, mu=mu, nf_in=nf, mu_c=mu-p.w*vf-p.v*vc,
               vc=vc, shift_error=vc+vf-target, dnf=n-nf, charge=abs(r["nu"]-target),
               d_attained=r["nu"]-nu, c_train=train_error, c_test=rel(c[~use], ac[~use]),
               f_test=rel(f, af), nf=n,
               dd_lower=max(abs(n-nf), abs(2*r["dm"][:8, :8].trace().real-8-vc)/16))
    for eta in (.125, .5, .25):
        snew, diag = _ipt_consistent(r["Gf"], s, mu, nf, n, w, cpu.beta, eta)
        out["ds_"+str(eta)] = abs(snew-s).max()/max(abs(snew).max(), 1e-9)
    out.update(pair=diag["nn"], margin=diag["nn"]-pair_min(n), mt=diag["mut"])
    if ref is not None:
        # Validation against the actual retained, unexported dm for a fresh solution.
        real_vc = 2*ref["dm"][:8, :8].trace().real-8
        out["vc_error"] = vc-real_vc
    if gpu:
        from ipt_gpu.resident import solve_resident
        # The unexported components are immaterial for lmf and take their symmetric values.
        # Passing the CPU charge as the target keeps mu frozen in the first step if within tolerance.
        for label, mixed in (("fp64", False), ("mixed", True)):
            sol = solve_resident(r["nu"], seed=dict(w=w, sig=s, dm=dm, mu=mu), maxit=1,
                                 mix=1., verbose=False, mixed=mixed)
            first = sol["hist"][0]
            out[label+"_dmu"] = first[1]-mu
            out[label+"_dcharge"] = first[9]-r["nu"]
            out[label+"_dsigma"] = rel(sol["sig"], snew)
            out[label+"_dn"] = first[3]-n
            out[label+"_dD"] = first[5]-diag["nn"]
    return out


def process(out, name, fresh, gpu):
    sys.path.insert(0, str(ORIGINAL))
    import dmft_ipt as cpu
    with np.load(data_path()/"theory/ipt"/(name+".npz"), allow_pickle=False) as stream:
        data = {k: stream[k] for k in ("w", "nu", "n_f", "mu", "sigma", "A_f", "A_c")}
        p = Model.from_params(json.loads(str(stream["params_json"]))["thf"])
        if p.u != cpu.U or cpu.TERMS != {"lmf"} or float(stream["T_K"]) != 11.6:
            raise ValueError("Unexpected model")
    lat = Lattice.build(p, 6)
    cpu_lat = cpu.Lattice(*cpu.sample_BZ_direct(6), cpu.SBhamiltonian(), data["w"], 1/(11.6*cpu.KB))
    rows, failures, checks = [], [], []
    for j in range(len(data["nu"])):
        try:
            result = one(data, j, p, lat, cpu_lat, None, gpu)
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as e:
            failures.append(dict(nu=float(data["nu"][j]), error=str(e)))
            continue
        rows.append(dict(model=name, **result))
    if fresh and name == CONTROL:
        for path in sorted(fresh.glob("*/nu_*.npz")):
            with np.load(path, allow_pickle=False) as r:
                g = -r["Gloc"].imag/np.pi
                if str(r["params_json"]) != (out/"params.json").read_text():
                    raise ValueError("Calibration parameters changed")
                proxy = dict(w=r["w"], nu=[r["nu"]], n_f=[r["nf"]], mu=[r["mu"]],
                             sigma=[r["sig"].astype(np.complex64)],
                             A_f=[g[:, 8:].sum(axis=1).astype(np.float32)],
                             A_c=[g[:, :8].sum(axis=1).astype(np.float32)])
                result = one(proxy, 0, p, lat, cpu_lat, r, False)
                checks.append(dict(engine=path.parent.name, sha256=digest(path), **result))
        write_csv(out/"calibration.csv", checks)
    write_csv(out/"inverse.csv", rows)
    json_dump(out/"failures.json", failures)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--single", help=argparse.SUPPRESS)
    ap.add_argument("--fresh", type=Path)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--models", nargs="+", help="Subset, filenames without extension")
    a = ap.parse_args()
    files = sorted((data_path()/"theory/ipt").glob("*.npz"), key=lambda x: (x.stem != CONTROL, x.name))
    if a.single:
        if a.single not in {p.stem for p in files}:
            ap.error("Wrong input")
        process(a.out, a.single, a.fresh, a.gpu)
        return
    if a.models:
        files = [f for f in files if f.stem in a.models]
        if len(files) != len(a.models):
            ap.error("Unexpected models")
    prepare(a.out, hashes={f.name: digest(f) for f in files}, fresh=str(a.fresh), gpu=a.gpu,
            threads=4, rng=None, gamma=1., length=6, eta=[.125, .25, .5])
    rows = []
    for file in files:
        local = a.out/file.stem
        local.mkdir()
        env = model_env(file.stem, local)
        env["IPT_NPROC"] = "4"
        cmd = [sys.executable, str(Path(__file__).resolve()), str(local.resolve()), "--single", file.stem]
        if a.fresh:
            cmd.extend(["--fresh", str(a.fresh.resolve())])
        if a.gpu:
            cmd.append("--gpu")
        with (local/"driver.log").open("x") as log:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        with (local/"inverse.csv").open() as f:
            batch = list(csv.DictReader(f))
        print(file.stem, len(batch), *(max(abs(float(r[k])) for r in batch)
              for k in ["c_test", "f_test", "d_attained"]), flush=True)
        rows.extend(batch)
    write_csv(a.out/"inverse.csv", rows)


if __name__ == "__main__":
    main()
