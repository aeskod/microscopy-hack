"""Проверка архивных решений IPT в общих уравнениях и продолжение при ν=1.8."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external/tbg-ipt"
ARCHIVES = {
    "cpu": "perf40/cpu-grid-01",
    "fp64": "perf40/full",
    "mixed": "next/scan/resident_01",
    "accelerated": "next/scan/accelerated_01",
}
PARAMS = ROOT / "outputs/rtx4080/th1.06_xi10_eps6.json"
W = np.arange(-1200, 1201) / 4
BETA = 1 / (0.08617333262 * 11.6)


def setup():
    os.environ.update(IPT_PARAMS=str(PARAMS), IPT_TERMS="lmf", IPT_T0="0",
                      IPT_BACKEND="numba", IPT_NPROC="3", NUMBA_NUM_THREADS="3")
    for key in ["IPT_U", "IPT_U2"]:
        os.environ.pop(key, None)
    sys.path.insert(0, str(UPSTREAM / "src"))
    import dmft_ipt as solver
    return solver.Lattice(*solver.sample_BZ_direct(6), solver.SBhamiltonian(), W, BETA, 1.0)


def checkpoint(name, target):
    return ROOT / "outputs" / ARCHIVES[name] / f"nu_{target:+.2f}.npz"


def read(path):
    with np.load(path, allow_pickle=False) as z:
        if (z["terms"].tolist() != ["lmf"] or z["params_json"].item() != PARAMS.read_text()
                or not np.array_equal(z["w"], W)):
            raise ValueError(f"Incompatible model or grid in {path}")
        for key, expected in dict(sample_len=6, gamma_c=1, eta=.25, eta_s=0, T=11.6,
                                  beta=BETA, U=58.16, theta=1.06).items():
            if not np.isclose(z[key], expected, rtol=1e-12, atol=0):
                raise ValueError(f"Incompatible {key} in {path}")
        return {key: z[key] for key in ("sig", "dm", "mu", "Gloc", "nu", "hist", "converged")}


def rel_l2(x, y):
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


def spectra(g):
    a = -g.imag / np.pi
    return a[:, 8:].sum(axis=1), a[:, :8].sum(axis=1)


def residuals(sig, dm, new_sig, new_dm):
    return (float(np.max(abs(sig - new_sig)) / max(np.max(abs(new_sig)), 1e-9)),
            float(np.max(abs(dm - new_dm))))


def project(lat, target, dm, sig, mu, tol):
    import dmft_ipt as solver
    n = float(dm[8:, 8:].trace().real / 4)
    h = solver.mean_field_terms({"up": dm, "down": dm}, "up")
    if tol is None:
        r = lat.green_sum(mu, sig, h, n, full_c=True)
    else:
        mu, r = solver.find_mu(lat, target, sig, h, n, mu, tol=tol, full_c=True)
    d = r["dm"].copy()
    d[8:, 8:] = np.eye(4) * r["nf"]
    s, diag = solver._ipt_consistent(r["Gf"], sig, mu, n, r["nf"], W, BETA, .25)
    return mu, r, d, s, diag


def polish(lat, name, z, out):
    """Одинаковое детерминированное продолжение трёх сохранённых состояний."""
    dm, sig, mu = z["dm"], z["sig"], float(z["mu"])
    hist = []
    for _ in range(250):
        mu, r, d, s, _ = project(lat, 1.8, dm, sig, mu, 1e-9)
        ds, dd = residuals(sig, dm, s, d)
        hist.append([mu, r["nu"], r["nf"], ds, dd])
        if len(hist) == 250 or abs(r["nu"] - 1.8) >= 1e-9 or (ds < 1e-5 and dd < 1e-6):
            break
        dm = .9 * dm + .1 * d
        sig = .9 * sig + .1 * s
    np.savez(out / f"polish_{name}.npz", hist=hist, Gloc=r["Gloc"], sig=sig,
             dm=dm)
    print(name, len(hist), hist[-1], flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pauli_margin(n, pair, count=8):
    """Запас до точных границ <n_i n_j> при перестановочной симметрии."""
    m = np.floor(count * n)
    lower = (2 * m * count * n - m * (m + 1)) / (count * (count - 1))
    return min(pair - lower, n - pair)


def pre_clip(g, sig, mu, n, diag):
    import ipt
    base = 1 / g - mu + 58.16 * 7 * (n - .5) + sig
    rho = -(1 / (base + diag["mut"])).imag / np.pi
    s2 = ipt.sigma2(np.maximum(rho, 0), W, BETA, 58.16, 8)
    b = ipt.b_func(W, mu, diag["mut"], diag["n0"], BETA, 58.16, 8, .25)
    raw = diag["a"] * s2 / (1 - b * s2)
    return dict(raw_max_imag=float(raw.imag.max()), weiss_min=float(rho.min()),
                weiss_weight=float(np.trapezoid(np.maximum(rho, 0), W)))


def profile(lat, z, target, official):
    dm, sig, mu = z["dm"], z["sig"], float(z["mu"])
    _, r, d, s, diag = project(lat, target, dm, sig, mu, None)
    ds, dd = residuals(sig, dm, s, d)
    a = -z["Gloc"].imag / np.pi
    weights = np.trapezoid(a, W, axis=0)
    eig = np.linalg.eigvalsh(dm)
    af, ac = spectra(z["Gloc"])
    return dict(target=target, declared=bool(z["converged"]), iterations=len(z["hist"]),
                saved_dsig=float(z["hist"][-1, 7]), saved_ddm=float(z["hist"][-1, 8]),
                dsig=ds, ddm=dd, charge=abs(r["nu"] - target),
                saved_charge=abs(float(z["nu"]) - target),
                internal_charge=abs(2 * dm.trace().real - 12 - target),
                green_l2=rel_l2(r["Gloc"], z["Gloc"]),
                official_f=rel_l2(af, official[0]), official_c=rel_l2(ac, official[1]),
                pauli_margin=pauli_margin(r["nf"], diag["nn"]),
                min_dm=eig.min(), max_dm=eig.max(), max_imag=sig.imag.max(), min_a=a.min(),
                f_weight=weights[8:].mean(), c_min=weights[:8].min(), c_max=weights[:8].max(),
                **pre_clip(r["Gf"], sig, mu, dm[8:, 8:].trace().real / 4, diag))


def paired(path, data):
    pairs = json.loads(path.read_text())
    meta = pairs["metadata"]
    if meta["source_sha256"] != sha(data):
        raise ValueError("Mismatched published map")
    for target, starts in meta["seed_sources"].items():
        for label, files in starts.items():
            for item in files:
                name = "mixed" if label == "gpu_right" else "cpu"
                if sha(checkpoint(name, item["nu"])) != item["sha256"]:
                    raise ValueError(f"Incompatible start {label} for {target}")
    rows = []
    for case in pairs["histories"]:
        h = case["backends"]
        if "cpu" not in h:
            continue
        for name in ("fp64", "mixed", "accelerated"):
            if name not in h:
                continue
            cpu, gpu = np.array(h["cpu"]), np.array(h[name])
            length = min(len(cpu), len(gpu))
            delta = abs(cpu[:length, 1] - gpu[:length, 1])
            hits = np.flatnonzero(delta > .01)
            rows.append(dict(target=case["target_nu"], start=case["start"], phase=case["phase"],
                             backend=name, first_mu_error=delta[0],
                             first_above_10ueV=int(hits[0]+1) if hits.size else None))
    return dict(sha256=sha(path), trajectories=rows)


def audit(lat, out):
    source = Path(os.environ["CASCADE_HUNTERS_DATA"]) / "theory/ipt/th1.06_xi10_eps6.npz"
    with np.load(source) as z:
        np.testing.assert_array_equal(z["w"], W)
        np.testing.assert_allclose(z["nu"], np.arange(39) / 10, atol=1e-4, rtol=0)
        if z["T_K"] != 11.6 or json.loads(str(z["params_json"])) != json.loads(PARAMS.read_text()):
            raise ValueError("Incompatible official map")
        af, ac = z["A_f"], z["A_c"]
    report = {}
    for name in ARCHIVES:
        rows = []
        for i in range(39):
            target = i / 10
            path = checkpoint(name, target)
            row = profile(lat, read(path), target, (af[i], ac[i]))
            rows.append(row | dict(sha256=sha(path)))
        report[name] = rows
        print(name, [r["target"] for r in rows if r["dsig"] >= .005
                     or r["ddm"] >= .0005 or r["charge"] >= .0001], flush=True)
    pairs = paired(ROOT / "outputs/gpu_validation/starts/paired/paired.json", source)
    result = dict(archives=report, paired=pairs, map_sha256=sha(source))
    (out / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--polish", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(command=sys.argv, machine=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, script_sha256=sha(Path(__file__)), params_sha256=sha(PARAMS),
                revisions={p.name: subprocess.check_output(["git", "rev-parse", "HEAD"],
                           cwd=p, text=True).strip() for p in (ROOT, UPSTREAM)})
    (args.out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    lat = setup()
    if args.polish:
        for name in ("cpu", "fp64", "mixed"):
            polish(lat, name, read(checkpoint(name, 1.8)), args.out)
    else:
        audit(lat, args.out)


if __name__ == "__main__":
    main()
