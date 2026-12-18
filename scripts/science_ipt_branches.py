"""One-factor refinements of the original lmf equations and frozen-charge probes."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq
from scipy.special import expit

from cascade_science.ipt_reference import Matsubara, pair_min
from cascade_science.thf_reference import Lattice
from science_ipt_replay import rel, setup
from science_ipt_runs import CONTROL, KB, data_path, digest, json_dump, prepare
from science_ipt_weights import write_csv

BETA = 1/(11.6*KB)
CASES = {
    "base": (6, 300., .25, .25),
    "coarse": (6, 300., .5, .25),
    "half": (6, 300., .125, .25),
    "quarter": (6, 300., .0625, .25),
    "eighth": (6, 300., .03125, .25),
    "wide": (6, 600., .25, .25),
    "wide_fine": (6, 600., .0625, .25),
    "eta": (6, 300., .25, .125),
    "fine_eta": (6, 300., .0625, .0625),
    "k4": (4, 300., .25, .25),
    "k12": (12, 300., .25, .25),
    "k24": (24, 300., .25, .25),
    "joint": (12, 450., .0625, .0625),
}


def read(path):
    with np.load(path, allow_pickle=False) as z:
        if (z["terms"].tolist() != ["lmf"] or float(z["T"]) != 11.6 or
                int(z["sample_len"]) != 6 or not bool(z["converged"])):
            raise ValueError(f"Wrong starting point {path}")
        return {k: z[k] for k in ("mu", "sig", "w", "dm", "Gf")}


def inputs(folder, nu):
    paths = {"cpu": folder / "cpu" / f"nu_{nu:+.2f}.npz"}
    if nu == 1.8:
        for mode in ("fp64", "accelerated"):
            paths[mode] = folder / mode / f"nu_{nu:+.2f}.npz"
        paths["right"] = folder / "cpu/nu_+1.90.npz"
    return paths


def start(path, w):
    initial = read(path)
    old = initial["w"]
    sig = np.interp(w, old, initial["sig"])
    outside = abs(w) > old[-1]
    sig[outside] *= old[-1]/abs(w[outside])
    return float(initial["mu"]), initial["dm"], sig


@lru_cache(maxsize=1)
def environment(k, width, step):
    from ipt_gpu import symmetric
    from ipt_gpu.impurity import make_ipt
    import thf
    w = np.arange(-round(width/step), round(width/step)+1)*step
    lat = symmetric.Workspace(*thf.sample_BZ_direct(k), w, BETA, 1.)
    return w, lat, make_ipt(w, BETA, thf.U, 8)


def trace(z, w, rho):
    return np.trapezoid(rho / (z - w), w)


def polish(nu, path, spec, p, out, maxit):
    from ipt_gpu import symmetric
    k, width, step, eta = spec
    w, lat, update = environment(k, width, step)
    mu, dm, sig = start(path, w)
    hist = []
    for it in range(maxit):
        n = dm[8, 8].real
        shifts = symmetric.mean_field({"up": dm}, "up")
        mu, r = lat.evaluate(nu, sig, shifts, n, mu, 1e-9, True)
        new, aux = update(r["Gf"], sig, mu, n, r["nf"], w, BETA, eta)
        ds = abs(new-sig).max()/max(abs(new).max(), 1e-9)
        dd = abs(r["dm"]-dm).max()
        dq = abs(r["nu"]-nu)
        hist.append((mu, r["nf"], aux["mut"], aux["nn"], ds, dd, dq))
        ok = ds < 1e-5 and dd < 1e-6 and dq < 1e-9
        if ok or it+1 == maxit or dq >= 1e-9:
            break
        sig = .9*sig + .1*new
        dm = .9*dm + .1*r["dm"]
    af = -r["Gf"].imag / np.pi
    ac = -r["Gloc"][:, :8].mean(axis=1).imag / np.pi
    base = 1/r["Gf"] - mu + 7*p.u*(n-.5) + sig
    weiss = -(1/(base+aux["mut"])).imag / np.pi
    s0 = trace(1j*np.pi/BETA, w, -sig.imag/np.pi)
    np.savez_compressed(out, hist=hist, w=w, sig=sig, dm=dm, mu=mu, Gf=r["Gf"], ac=ac,
                        converged=ok, weiss=weiss, nu=r["nu"])
    return dict(verified=bool(ok), it=len(hist), mu=mu, n=r["nf"], mt=aux["mut"], ds=ds, dd=dd,
                dq=dq, margin=aux["nn"]-pair_min(r["nf"]), wf=np.trapezoid(af, w),
                w0=np.trapezoid(weiss, w), peak=w[np.argmax(af)], sig0_re=s0.real, sig0_im=s0.imag)


def frozen(p, seed, target, window, half_steps, file):
    """The chemical potential is the only variable. Neither Sigma nor H is updated."""
    lat = Lattice.build(p, 6)
    z = read(seed)
    w, sig, dm, mu = (z[x] for x in ("w", "sig", "dm", "mu"))
    vf = 2*dm[8:, 8:].trace().real - 4
    vc = 2*dm[:8, :8].trace().real - 8
    hf = p.w*vc + 7*p.u*vf/8
    hc = p.w*vf + p.v*vc
    weights = expit(-BETA*w) * (w[1]-w[0]) / np.pi
    occupied = w < 40
    f = w[occupied] - hf - sig[occupied]
    c = w[occupied] - hc + 1j

    def residual(m):
        gf, gc = lat.green(f + m, c + m)
        return (-(weights[occupied] @ (8*gf.imag+16*gc.imag)) + 16/(np.pi*w[-1])
                - 12 - target)

    xs = np.linspace(mu-window, mu+window, 2*half_steps+1)
    ys = np.array([residual(x) for x in xs])
    crossings = np.flatnonzero(np.signbit(ys[:-1]) != np.signbit(ys[1:]))
    roots = [brentq(residual, xs[i], xs[i+1], xtol=1e-11) for i in crossings]
    # Auxiliary causal model from the saved negative imaginary part. Its
    # real part and unresolved tails need not match the original interpolant.
    m = Matsubara(BETA, 512)
    st = np.trapezoid((-sig.imag/np.pi) / (m.z[:, None] - w), w, axis=1)
    def causal(x):
        gf, gc = lat.green(m.z + x - hf - st, m.z + x - hc + 1j)
        return 8*m.trace(gf)+16*m.trace(gc)-target
    smooth = np.array([causal(x) for x in xs])
    root = brentq(causal, mu-40, mu+40)
    np.savez(file, mu=xs, real=ys, causal=smooth, roots=roots, causal_root=root)
    return dict(mu=float(mu), target=target, span=window, step=float(xs[1]-xs[0]), roots=roots,
                slopes=[float((residual(r+1e-5)-residual(r-1e-5))/2e-5) for r in roots],
                min_slope=float((np.diff(ys)/np.diff(xs)).min()), causal_root=float(root),
                min_causal_slope=float((np.diff(smooth)/np.diff(xs)).min()))


def differences(folder, results):
    pairs = []
    for case, (k, width, dw, eta) in CASES.items():
        keys = [r["start"] for r in results if r["case"] == case and r["nu"] == 1.8 and r.get("verified")]
        for i, left in enumerate(keys):
            for right in keys[i+1:]:
                def spectra(label):
                    with np.load(folder/f"1.8_{case}_{label}.npz") as z:
                        return -z["Gf"].imag / np.pi
                a, b = spectra(left), spectra(right)
                pairs.append(dict(case=case, left=left, right=right, raw=rel(a,b),
                                  sigma_1=rel(gaussian_filter1d(a, 1/dw), gaussian_filter1d(b, 1/dw))))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--maxit", type=int, default=350)
    parser.add_argument("--frozen", action="store_true")
    a = parser.parse_args()
    cfg, p, _ = setup(a.folder)
    if cfg["model"] != CONTROL:
        parser.error("Use the control run")
    starts = {nu: inputs(a.folder, nu) for nu in (0., .9, 1.8, 2., 3.3)}
    prepare(a.out, model=cfg, cases=CASES, mix=.1, maxit=a.maxit, rng=None,
            seeds={str(x): digest(x) for group in starts.values() for x in group.values()})
    if a.frozen:
        results = {}
        for nu in (0., .9, 1.8):
            for key, path in starts[nu].items():
                label = f"{nu}_{key}"
                results[label] = frozen(p, path, nu, 1.2, 600, a.out / f"{label}.npz")
                print(label, results[label], flush=True)
        json_dump(a.out / "frozen.json", results)
        return
    results = []
    for case, spec in CASES.items():
        for nu, group in starts.items():
            for tag, path in group.items():
                label = f"{nu}_{case}_{tag}"
                row = dict(nu=nu, case=case, start=tag)
                try:
                    row.update(polish(nu, path, spec, p, a.out / f"{label}.npz", a.maxit))
                except (FloatingPointError, ValueError, ZeroDivisionError) as exc:
                    row.update(verified=False, error=str(exc))
                results.append(row)
                print(label, row, flush=True)
    json_dump(a.out / "results.json", results)
    write_csv(a.out / "pairs.csv", differences(a.out, results))


if __name__ == "__main__":
    main()
