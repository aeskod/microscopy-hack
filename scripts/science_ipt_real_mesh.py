"""Frozen real-axis k integration. Use actual CPU and CUDA sums, with no charge search."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from cascade_science.hexagon_rules import axial, points, sums
from cascade_science.radial import Hexagon
from science_ipt_replay import setup
from science_ipt_runs import CONTROL, digest, json_dump, prepare
from science_ipt_weights import write_csv

METHODS = ("vertices", "outer4", "outer8")


@dataclass
class Fixed:
    origin: str
    nu: float
    mu: float
    w: np.ndarray
    beta: float
    sig: np.ndarray
    h: np.ndarray
    n: float
    f: np.ndarray
    c: np.ndarray
    saved: np.ndarray

    @classmethod
    def load(cls, path, p):
        import thf
        with np.load(path, allow_pickle=False) as z:
            mu, beta = float(z["mu"]), float(z["beta"])
            w, sig, dm = z["w"], z["sig"], z["dm"]
            nf = np.trace(dm[8:, 8:]).real/4
            h = thf.mean_field_terms({"up": dm, "down": dm}, "up")
            if (np.max(sig.imag) >= 0 or not np.array_equal(w, np.arange(-1200, 1201)*.25)
                    or z["terms"].tolist() != ["lmf"] or float(z["U"]) != p.u
                    or float(z["gamma_c"]) != 1. or int(z["sample_len"]) != 6):
                raise ValueError("Unexpected seed")
            diag = np.repeat([h[0, 0].real, h[8, 8].real], [8, 4])
            if np.max(abs(h-np.diag(diag))) > 1.e-10:
                raise ValueError("Non-scalar static potential")
            saved = traces(z["Gloc"])
        f, c = w+mu-diag[8]-7*p.u*nf-sig, w+mu-diag[0]+1j
        return cls(path.parent.name, float(path.stem[3:]), mu, w, beta, sig, h, nf, f, c, saved)

    def gpu(self, workspace):
        d = self.h.diagonal().real
        mu, result = workspace.evaluate(0., self.sig, (d[0], d[4], d[8], 0.), self.n, self.mu, 1.e6, True)
        if mu != self.mu:
            raise ArithmeticError("Frozen charge search moved")
        return traces(result["Gloc"])


def traces(gloc):
    return np.stack([gloc[:, 8:].mean(axis=1), gloc[:, :8].mean(axis=1)], axis=1)


def reference(p, states, order, tol):
    f = np.concatenate([s.f for s in states])
    c = np.concatenate([s.c for s in states])
    base = np.column_stack(Hexagon(p, order, False).green(f, c))
    pending = np.arange(len(f))
    counts = []
    changes = np.full(len(f), np.inf)
    for n in (2*order, 4*order, 8*order):
        if not len(pending):
            break
        high = np.column_stack(Hexagon(p, n, False).green(f[pending], c[pending]))
        changes[pending] = np.amax(abs(base[pending]-high), axis=1)
        base[pending] = high
        pending = pending[changes[pending] > tol]
        counts.append(dict(order=n, pending=len(pending), worst=float(np.max(changes))))
        print("integration", counts[-1], flush=True)
    if not np.isfinite(base).all() or not np.isfinite(changes).all():
        raise ArithmeticError("Invalid radial reference")
    return base.reshape(len(states), -1, 2), changes.reshape(len(states), -1), counts


def geometry(p, length):
    import thf
    ks, wt = thf.sample_BZ_direct(length)
    i, j, weights = axial(length, METHODS)
    radius = 2*1.703*np.sin(np.deg2rad(p.theta)/2)
    b = np.rint(-ks[:, 0]*(2*length/(np.sqrt(3)*radius))).astype(int)
    a = np.rint(ks[:, 1]*length/radius-b/2).astype(int)
    linear = lambda x, y: (y+length)*(2*length+1)+x+length
    index = np.argsort(linear(a, b))
    if not np.array_equal(a[index], i) or not np.array_equal(b[index], j):
        raise ArithmeticError("Changed BZ lattice")
    delta_k = max(abs(ks[index, 0]+1j*ks[index, 1]-points(p, i, j, length)))
    delta_weight = max(abs(wt[index]-weights[:, 0]))*(3*length*length)
    if max(delta_k, delta_weight) > 1.e-12:
        raise ArithmeticError("Changed geometry or weights")
    ordered = np.empty_like(weights)
    ordered[index] = weights
    ordered[:, 0] = wt
    # Check the actual keys used by the CUDA orbit compression for spurious mergers.
    z = ks[:, 0]+1j*ks[:, 1]
    r = abs(z)
    phase = np.divide(z, r, out=np.zeros_like(z), where=r != 0)
    rounded = np.round(np.column_stack([r/max(r), (phase**3).real]), 12)
    _, idx, grp = np.unique(rounded, axis=0, return_index=True, return_inverse=True)
    exact = np.column_stack([a*a+a*b+b*b, a*b*(a+b)])
    if not np.array_equal(exact[idx[grp]], exact):
        raise ArithmeticError("Inequivalent points in an orbit")
    info = dict(length=length, nodes=len(ks), exact_orbits=len(np.unique(exact, axis=0)),
                used_orbits=len(idx), delta_k=delta_k, delta_weight=delta_weight)
    return ks, ordered.T, info


def errors(state, y, base, change, tol):
    w = state.w
    mask = change <= tol
    if not mask.any() or not np.isfinite(y).all():
        raise ValueError("Unresolved measurement")
    diff = abs(y-base)
    af, ac = ((y-base).imag/np.pi).T
    fd = .5*(1-np.tanh(.5*state.beta*w))
    charge = -.25*(fd @ (8*af+16*ac))
    # On incomplete windows retain errors against the last estimate as sensitivities only.
    return dict(origin=state.origin, nu=state.nu, resolved=int(mask.sum()),
                maximum=float(np.max(diff[mask])), worst_all=float(diff.max()),
                peak_w=w[np.argmax(diff.max(axis=1))], norm_f=float(np.linalg.norm(af)/np.linalg.norm(base[:, 0].imag/np.pi)),
                norm_c=float(np.linalg.norm(ac)/np.linalg.norm(base[:, 1].imag/np.pi)), charge=charge,
                max_imag=float(y.imag.max()), saved=float(np.max(abs(y-state.saved))))


def run(out, p, length, states, source, changes, tol):
    import thf
    from ipt_gpu import symmetric
    from lattice import Lattice
    ks, weights, info = geometry(p, length)
    probe = next(s for s in states if s.nu == 1.8)
    data, checks, stored = [], [], []
    key = None
    for method, wgt in zip(METHODS, weights, strict=True):
        ws = symmetric.Workspace(ks, wgt, probe.w, probe.beta, 1.)
        if len(ws.k) != info["used_orbits"]:
            raise ArithmeticError("Orbit mismatch")
        y = np.array([s.gpu(ws) for s in states])
        for st, value, ref, diff in zip(states, y, source, changes, strict=True):
            data.append(dict(length=length, method=method, **errors(st, value, ref, diff, tol)))
        stored.append(y)
        if length <= 24:
            original = Lattice(ks, wgt, thf.SBhamiltonian(), probe.w, probe.beta, 1.)
            for j, st in enumerate(states):
                if st.nu != 1.8:
                    continue
                cpu = traces(original.green_sum(st.mu, st.sig, st.h, st.n)["Gloc"])
                val = sums(p, length, st.f, st.c, (method,))[:, 0]
                checks.append(dict(length=length, method=method, origin=st.origin,
                                   cpu_gpu=np.max(abs(cpu-y[j])), cpu_formula=np.max(abs(cpu-val)),
                                   gpu_formula=np.max(abs(y[j]-val))))
        if length == 12:
            alternate = symmetric.lattice(ks, wgt, None, probe.w, probe.beta, 1.)
            cached = probe.gpu(alternate)
            direct = probe.gpu(ws)
            if key is None:
                key = alternate
            info[method+"_cached_change"] = float(np.max(abs(direct-cached)))
            info[method+"_reuses_first"] = bool(alternate is key)
    np.savez_compressed(out/f"L{length}.npz", **dict(zip(METHODS, stored, strict=True)))
    return data, checks, info


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("out", type=Path)
    a.add_argument("--source", type=Path, default=Path("outputs/runs/control"))
    a.add_argument("--sizes", nargs="+", type=int, default=[6, 12, 24, 48, 96, 192, 384])
    a.add_argument("--only", type=float, nargs="+")
    a.add_argument("--order", type=int, default=640)
    a.add_argument("--tol", type=float, default=1.e-9)
    args = a.parse_args()
    settings, p, _ = setup(args.source)
    if (settings["model"] != CONTROL or not 128 <= args.order <= 960 or not 0 < args.tol <= 1.e-6
            or any(not 6 <= n <= 500 for n in args.sizes) or sorted(set(args.sizes)) != args.sizes):
        a.error("Unexpected control data, sizes or tolerance")
    files = [f for typ in ("cpu", "fp64") for f in sorted((args.source/typ).glob("nu_*.npz"))
             if not args.only or float(f.stem[3:]) in args.only]
    if (not args.only and len(files) != 78) or (args.only and 1.8 not in args.only):
        a.error("Expect both complete runs or select a subset including 1.8")
    prepare(args.out, inputs={str(f): digest(f) for f in files}, sizes=args.sizes, methods=METHODS,
            order=args.order, tol=args.tol, seed=None, model=CONTROL, solver="CUDA FP64, frozen")
    states = [Fixed.load(path, p) for path in files]
    ref, diff, counts = reference(p, states, args.order, args.tol)
    json_dump(args.out/"orders.json", counts)
    np.savez_compressed(args.out/"reference.npz", values=ref, drifts=diff, w=states[0].w,
                        origins=[s.origin for s in states], nu=[s.nu for s in states])
    results, checks, geometries = [], [], []
    for length in args.sizes:
        d, c, g = run(args.out, p, length, states, ref, diff, args.tol)
        results.extend(d)
        checks.extend(c)
        geometries.append(g)
        print(g, flush=True)
    write_csv(args.out/"changes.csv", results)
    if checks:
        write_csv(args.out/"controls.csv", checks)
    json_dump(args.out/"geometry.json", geometries)


if __name__ == "__main__":
    main()
