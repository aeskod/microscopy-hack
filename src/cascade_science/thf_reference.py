"""Independent symmetric THF lattice and Matsubara DMFT for the lmf model.

One valley, one spin. The other valley has the same momentum sum by time
reversal. Ordering: f doublet, Gamma3, Gamma1+2. Only the two orbital traces
are needed because the lmf energy depends on the total f and c charges.
"""
from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np
from numba import njit
from scipy.optimize import brentq

from .ipt_reference import Matsubara, interpolate, moment, pair_min


@dataclass(frozen=True)
class Model:
    u: float = 57.95
    w: float = 47.12
    v: float = 48.33
    theta: float = 1.05
    gamma: float = -24.75
    m: float = 3.697
    velocity: float = -4303.
    prime: float = 1622.
    lam: float = .3375

    @classmethod
    def from_params(cls, thf):
        if thf.get("T0", 0) != 0:
            raise ValueError("This reference requires t0 = 0")
        return cls(*(float(thf[k]) for k in ("U", "WAV", "V", "THETA", "GAMMA", "M",
                                             "VSTAR", "VSTARP", "LAM_AM")))


def mesh(model, length):
    """Axial coordinates on a hexagon, no rotation of a seed wedge."""
    if length < 1 or int(length) != length:
        raise ValueError("Positive integer length required")
    x = np.arange(-length, length + 1)
    i, j = np.meshgrid(x, x)
    faces = np.abs(np.stack([i, j, i + j]))
    keep = faces.max(axis=0) <= length
    hits = (faces == length).sum(axis=0)[keep]
    weights = 1 / (hits + 1) / (3 * length**2)
    kt = 2 * 1.703 * np.sin(np.deg2rad(model.theta) / 2)
    k = (1j * i[keep] + (-np.sqrt(3) + 1j) / 2 * j[keep]) * (kt / length)
    return k, weights


def hamiltonian(model, k):
    kt = 2 * 1.703 * np.sin(np.deg2rad(model.theta) / 2)
    gaussian = np.exp(-.5 * (model.lam * 4 * np.pi / (3 * kt) * abs(k))**2)
    h = np.zeros((len(k), 6, 6), dtype=complex)
    h[:, 0, 2] = h[:, 1, 3] = model.gamma * gaussian
    h[:, 0, 3] = model.prime * k.conj() * gaussian
    h[:, 1, 2] = model.prime * k * gaussian
    h[:, 2, 4] = model.velocity * k
    h[:, 3, 5] = model.velocity * k.conj()
    h[:, 4, 5] = model.m
    return h + h.conj().transpose(0, 2, 1)


def rai_matrices(path):
    """Read the authors' duplicated W2dynamics nodes, both valleys, without extraction."""
    with ZipFile(path) as archive:
        file = archive.getinfo("w2dynamics_input_files/hk_weighted_2valleys.dat")
        if file.file_size != 22160152:
            raise ValueError("Unexpected matrix archive")
        raw = np.fromstring(archive.read(file).decode("ascii"), sep=" ")
    if tuple(raw[:3]) != (12150, 12, 12):
        raise ValueError("Unexpected dimensions")
    rows = raw[3:].reshape(12150, 291)
    idx, count = np.unique(rows[:, :2], axis=0, return_index=True, return_counts=True)[1:]
    h = np.ascontiguousarray(rows[idx, 3:]).view(complex).reshape(-1, 12, 12)
    a, b = [0, 1, 4, 5, 6, 7], [2, 3, 8, 9, 10, 11]
    if len(idx) != 2071 or np.any(h[:, a][:, :, b]) or np.any(h != h.conj().transpose(0, 2, 1)):
        raise ValueError("Unexpected valley or momentum structure")
    return np.concatenate([h[:, a][:, :, a], h[:, b][:, :, b]]), np.tile(count / 24300, 2)


@njit(cache=True, error_model="numpy")
def _sum(zf, zc, weights, energies, projectors):
    gf = np.zeros(len(zf), np.complex128)
    gc = np.zeros(len(zf), np.complex128)
    for j in range(len(zf)):
        f, c = zf[j], zc[j]
        for k in range(len(weights)):
            g = d0 = d1 = d2 = d3 = t0 = t1 = t2 = t3 = 0j
            for l in range(4):
                x, y = c.real - energies[k, l], c.imag
                v = complex(x, -y) * (1 / (x*x + y*y))
                g += v
                p, q, r = projectors[k, l, 0].real, projectors[k, l, 1].real, projectors[k, l, 2]
                d0 += v*p
                d1 += v*q
                d2 += v*r
                d3 += v*r.conjugate()
                v2 = v*v
                t0 += v2*p
                t1 += v2*q
                t2 += v2*r
                t3 += v2*r.conjugate()
            a, b = f - d0, f - d1
            det = a*b - d2*d3
            gf[j] += .5 * weights[k] * (a+b) / det
            gc[j] += .25 * weights[k] * (g + (b*t0 + a*t1 + d2*t3 + d3*t2) / det)
    return gf, gc


class Lattice:
    """Integrate c orbitals out exactly using their spectral projectors."""

    def __init__(self, h, weights, reduce=True):
        if (h.shape != (len(weights), 6, 6) or np.any(h[:, :2, :2]) or np.any(weights <= 0)
                or abs(sum(weights) - 1) > 1e-11 or not np.allclose(h, h.conj().transpose(0, 2, 1))):
            raise ValueError("Incompatible THF matrices or weights")
        if reduce:
            # Rotation by 120 degrees and reflection leave both block traces unchanged.
            k = h[:, 2, 4]
            keys = np.round(np.column_stack([abs(k)**2, (k**3).real]) / [1e4, 1e6], 11)
            _, i, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
            weights = np.bincount(inv, weights)
            h = h[i]
        self.weights = np.asarray(weights, dtype=float)
        self.h = h
        self.energies, vectors = np.linalg.eigh(h[:, 2:, 2:])
        w = vectors.conj().transpose(0, 2, 1) @ h[:, 2:, :2]
        self.variance = float(self.weights @ (abs(w)**2).sum(axis=(1, 2)) / 2)
        self.projectors = np.stack([abs(w[:, :, 0])**2, abs(w[:, :, 1])**2,
                                    w[:, :, 0].conj() * w[:, :, 1]], axis=2)

    @classmethod
    def build(cls, model, length, reduce=True):
        k, weights = mesh(model, length)
        return cls(hamiltonian(model, k), weights, reduce)

    def green(self, zf, zc):
        return _sum(zf, zc, self.weights, self.energies, self.projectors)

    def direct(self, zf, zc):
        """Dense six by six inverses, intended for a few test frequencies."""
        out = []
        for f, c in zip(zf, zc, strict=True):
            g = np.linalg.inv(np.diag([f]*2 + [c]*4) - self.h)
            diag = self.weights @ g.diagonal(axis1=1, axis2=2)
            out.append([diag[:2].mean(), diag[2:].mean()])
        return np.array(out).T


def crossing(fun, start, step=2., tol=1e-10):
    """Bracket an increasing occupation, then enforce the actual charge tolerance."""
    y = fun(start)
    if abs(y) < tol:
        return start
    sign = -1 if y > 0 else 1
    for _ in range(12):
        other = start + sign * step
        if y * fun(other) <= 0:
            root = brentq(fun, min(start, other), max(start, other), xtol=tol / 10)
            if abs(fun(root)) < 5 * tol:
                return root
            break
        step *= 2
    raise ValueError(f"Occupation root not resolved near {start}")


@dataclass
class State:
    vf: float
    mu_c: float
    mt: float
    sigma: np.ndarray


class Problem:
    """Fixed total charge lmf, with a choice of atomic reference for IPT."""

    def __init__(self, model, lattice, beta, size, broadening=1., convention="bare"):
        if convention not in ("bare", "local") or broadening < 0:
            raise ValueError("Unknown atomic reference or negative damping")
        self.model, self.lattice = model, lattice
        self.grid = Matsubara(beta, size)
        self.broadening = broadening
        self.convention = convention

    def atomic_shift(self, mu_f, hf):
        return hf if self.convention == "bare" else 0.

    def step(self, nu, state):
        p, mesh = self.model, self.grid
        u, z = p.u, mesh.z
        vf, vc = state.vf, nu - state.vf
        hc, hf = p.w*vf + p.v*vc, p.w*vc
        # mu_c is the chemical potential measured from the static c shift.
        static = hc - hf - 7*u*vf/8
        zf, zc = z + static - state.sigma, z + 1j*self.broadening
        last = [None, None]

        def charge(x):
            if x != last[0]:
                gf, gc = self.lattice.green(zf + x, zc + x)
                last[:] = x, (gf, gc)
            gf, gc = last[1]
            return 8 * mesh.trace(gf) + 16 * mesh.trace(gc) - nu

        mu_c = crossing(charge, state.mu_c)
        dnu = charge(mu_c)
        gf, gc = last[1]
        n = mesh.occ(gf)
        if not 0 < n < 1:
            raise FloatingPointError("Occupation outside the open interval")
        # G0^-1 = z + mt - Delta. The fitted mt here is relative to the f level.
        base = 1 / gf + state.sigma - mu_c - static
        mt = crossing(lambda x: mesh.occ(1 / (base + x)) - n, state.mt)
        g0 = 1 / (base + mt)
        n0 = mesh.occ(g0)
        pair = n*n + mesh.trace(state.sigma * gf) / (7*u) if u else n*n
        s2 = mesh.sigma2(g0, mt, self.lattice.variance, u)
        offset = self.atomic_shift(mu_c + hc - hf, hf)
        sigma = interpolate(z, s2, mesh.beta, u, mu_c + hc - hf + offset, mt + offset, n, pair, n0)
        raw = State(8*n - 4, mu_c, mt, sigma)
        row = dict(nu=nu, mu=mu_c + hc, mu_c=mu_c, mu_f=mu_c + hc - hf, shift=hf, mt=mt,
                   nf=n, pair=pair, margin=float(pair - pair_min(n)), moment=moment(n, pair, u),
                   charge_error=abs(dnu), n0_error=abs(n-n0), dvf=abs(raw.vf - vf),
                   ds=float(abs(sigma - state.sigma).max()), max_imag=float(sigma.imag.max()),
                   sigma0_re=state.sigma[0].real, sigma0_im=state.sigma[0].imag,
                   gf0_re=gf[0].real, gf0_im=gf[0].imag,
                   midpoint=-mesh.beta / np.pi * mesh.tau(gf, -mu_c-static,
                           (mu_c+static)**2 + self.lattice.variance + moment(n, pair, u))[mesh.size])
        return raw, row

    def solve(self, nu, seed=None, mix=.25, maxit=300, tol=1e-7, depth=5):
        """Damped multisecant iteration. Return the state whose residual was tested."""
        if not 0 < mix <= 1 or maxit < 1 or tol <= 0 or depth < 0:
            raise ValueError("Invalid iteration parameters")
        if seed is None:
            seed = State(nu, 0., 0., (.5 * self.model.u)**2 / self.grid.z)
        if seed.sigma.shape != (self.grid.size,):
            raise ValueError("Wrong frequency count")
        state, hist, xs, rs = seed, [], [], []

        def pack(s):
            return np.r_[40*s.vf, s.sigma.real, s.sigma.imag]

        for step in range(maxit):
            try:
                raw, row = self.step(nu, state)
            except (FloatingPointError, ValueError):
                if len(xs) < 2:
                    raise
                # Retry a plain step if extrapolation took the state outside its domain.
                xs.clear()
                rs.clear()
                state = fallback
                continue
            hist.append(row)
            if max(row["ds"], 40*row["dvf"]) < tol or step == maxit - 1:
                break
            x = pack(state)
            r = pack(raw) - x
            xs.append(x)
            rs.append(r)
            if len(xs) > depth + 1:
                xs.pop(0)
                rs.pop(0)

            def unpack(v):
                re, im = np.split(v[1:], 2)
                return State(v[0]/40, raw.mu_c, raw.mt, re + 1j*im)

            fallback = unpack(x + mix*r)
            state = fallback
            if len(xs) > 1:
                dr = np.diff(rs, axis=0).T
                dx = np.diff(xs, axis=0).T
                alpha = np.linalg.lstsq(dr, r, rcond=1e-9)[0]
                trial = x + mix*r - (dx + mix*dr) @ alpha
                extrapolated = unpack(trial)
                if (abs(extrapolated.vf) < 4 and np.max(extrapolated.sigma.imag) < 1e-10
                        and abs(trial-x).max() < 6 * max(abs(r).max(), tol)):
                    state = extrapolated
        else:
            raise RuntimeError("No final evaluation after rejected step")
        row = dict(hist[-1], iterations=len(hist), converged=bool(max(row["ds"], 40*row["dvf"]) < tol))
        return state, row, hist
