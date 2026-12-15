"""CUDA lattice backend for the pinned tbg-ipt solver."""
from functools import lru_cache
from inspect import signature
from pathlib import Path
from types import FunctionType

import cupy as cp
import numpy as np

import dmft_ipt
import thf
from . import symmetric
from .resident import Unsupported, shared_rng_lock, solve_accelerated, solve_resident
from lattice import Lattice
from thf import NF, U

# (Gamma3, Gamma1+2, f) orbitals in each valley of the THF basis.
_VALLEYS = np.array([[0, 1, 4, 5, 8, 9], [2, 3, 6, 7, 10, 11]])


@lru_cache(maxsize=None)
def _kernels(device):
    names = [f"green<{f},{full}>" for f in (2, 4) for full in ("true", "false")]
    module = cp.RawModule(code=Path(__file__).with_name("green.cu").read_text(),
                          options=("--std=c++17",), name_expressions=names)
    return {name: module.get_function(name) for name in names + ["integrate_k", "integrate_w"]}


def _rotate(h):
    """Diagonalize small static c blocks once per chemical potential search."""
    a, b = _VALLEYS
    separate = not (np.any(h[:, a[:, None], b]) or np.any(h[:, b[:, None], a]))
    if separate:
        h = h[:, _VALLEYS[:, :, None], _VALLEYS[:, None, :]].reshape(-1, 6, 6)
    c = h.shape[-1] * 2 // 3
    eps, u = np.linalg.eigh(h[:, :c, :c])
    packed = np.zeros_like(h, order="C")
    packed[:, np.arange(c), np.arange(c)] = eps
    packed[:, :c, c:] = u.conj().transpose(0, 2, 1) @ h[:, :c, c:]
    packed[:, c:, :c] = h[:, c:, :c] @ u
    packed[:, c:, c:] = h[:, c:, c:]
    return cp.asarray(packed), cp.asarray(u, order="C"), u


def _unrotate(integrals, u):
    c = u.shape[1]
    density = (integrals - integrals.conj().transpose(0, 2, 1)) / (-2j * np.pi)
    density[:, :c] = u @ density[:, :c]
    density[:, :, :c] = density[:, :, :c] @ u.conj().transpose(0, 2, 1)
    if c == 8:
        return density
    result = np.zeros((len(u) // 2, 12, 12), complex)
    result[:, _VALLEYS[:, :, None], _VALLEYS[:, None, :]] = density.reshape(-1, 2, 6, 6)
    return result


class GpuLattice(Lattice):
    """Synchronous FP64 k-sum. Keep the original CPU path for indexed diagnostics."""

    def __init__(self, *args, chunk_k=None, **kwargs):
        super().__init__(*args, **kwargs)
        if np.ndim(self.w) != 1 or not len(self.ks) or self.wk.shape != (len(self.ks),):
            raise ValueError("Expected a frequency vector and one weight per momentum")
        if chunk_k is not None and (not isinstance(chunk_k, int) or chunk_k < 1):
            raise ValueError("chunk_k must be a positive integer")
        self.device = cp.cuda.Device().id
        self.kernels = _kernels(self.device)
        self.chunk_k = chunk_k
        self._h = None
        self._w, self._fdw, self._wk = [
            cp.asarray(np.ascontiguousarray(x, np.float64))
            for x in (self.w, self.f * self.dw, self.wk)
        ]

    def green_sum(self, mu, sig_f, Hmf, n, want=("dm", "Gf", "Aorb"), k_index=None,
                  full_c=True, hk_extra=None):
        if k_index is not None:
            return super().green_sum(mu, sig_f, Hmf, n, want, k_index, full_c, hk_extra)
        if cp.cuda.Device().id != self.device:
            raise RuntimeError("Use the same CUDA device for the lifetime of a lattice")
        nw, nk = len(self.w), len(self.ks)
        if np.shape(sig_f) != (nw,) or np.shape(Hmf) != (12, 12) or self.wk.shape != (nk,):
            raise ValueError("Invalid self-energy, mean field or weight dimensions")
        hstat = np.array(Hmf, dtype=complex, copy=True)
        hstat[8:, 8:] += U * (NF - 1) * n * np.eye(4)
        h = np.asarray(self.H0k, dtype=np.complex128) + hstat
        if hk_extra is not None:
            h += hk_extra
        if h.shape != (nk, 12, 12):
            raise ValueError("Expected a 12 by 12 Hamiltonian per k")
        if not np.array_equal(self._h, h):
            self._rotated = _rotate(h)
            self._h = h
        packed, rotation, u = self._rotated
        d = packed.shape[-1]
        valleys = 12 // d
        warps = (nw + 31) // 32
        # Bound the two scratch arrays, including the last partial warp.
        per_k = 16 * (12 * nw + valleys * d * d * warps)
        batch = min(nk, self.chunk_k or nk, max(1, (256 << 20) // per_k), 65535 // valleys)
        if per_k > (256 << 20):
            raise ValueError("Frequency grid exceeds the per-batch workspace limit")
        sig = cp.asarray(np.ascontiguousarray(sig_f, complex))
        partial = cp.empty((batch * valleys, warps, d, d), complex)
        spectra = cp.empty((batch, 12, nw), complex)
        integrated = cp.empty_like(packed)
        local = cp.empty((12, nw), complex)
        gloc = np.zeros((12, nw), complex)
        green = self.kernels[f"green<{d // 3},{str(bool(full_c)).lower()}>"]
        for start in range(0, nk, batch):
            count = min(batch, nk - start)
            offset = start * valleys
            blocks = count * valleys
            green(((nw + 127) // 128, blocks), (128,),
                  (packed[offset:], rotation[offset:], self._w, sig, self._fdw,
                   np.float64(mu), np.float64(self.gc), np.int32(nw), partial, spectra))
            self.kernels["integrate_w"](((blocks * d * d + 127) // 128,), (128,),
                (partial, np.int32(blocks), np.int32(d*d), np.int32(warps), integrated[offset:]))
            self.kernels["integrate_k"](((12 * nw + 127) // 128,), (128,),
                (spectra, self._wk[start:], np.int32(count), np.int32(12*nw),
                 np.int32(0 if full_c else d*2//3*nw), local))
            gloc += local.get()
        dmk = _unrotate(integrated.get(), u)
        if valleys == 2:
            gloc = gloc[np.argsort(_VALLEYS.ravel())]
        if not (np.isfinite(dmk).all() and np.isfinite(gloc).all()):
            raise FloatingPointError("Non-finite CUDA lattice result")
        dm = np.einsum("k,kij->ij", self.wk, dmk)
        out = self._finish(dm, gloc.T.copy(), self.w)
        dmk[:, :8, :8] += np.eye(8) * self.gc / (np.pi * -self.w[0])
        out["dmk"] = 0.5 * (dmk + dmk.conj().transpose(0, 2, 1))
        return out


# Bind the upstream iteration to our lattice without changing the CPU solver
# in the same interpreter (needed for side-by-side benchmarks).
_cpu = dmft_ipt.solve
_signature = signature(_cpu)


def _bind_solver(**bindings):
    return FunctionType(_cpu.__code__, {**vars(dmft_ipt), **bindings},
                        "solve_gpu", _cpu.__defaults__, _cpu.__closure__)


_general = _bind_solver(Lattice=GpuLattice)
_fast = _bind_solver(Lattice=symmetric.lattice, find_mu=symmetric.find_mu,
                     mean_field_terms=symmetric.mean_field, _ipt_consistent=symmetric.ipt_step)


def solve_hybrid(*args, **kwargs):
    """Keep the upstream Python iteration and run the lattice on CUDA."""
    inputs = _signature.bind(*args, **kwargs).arguments
    if inputs.get("mix", .3) <= 0 and inputs.get("rng_seed") is None:
        with shared_rng_lock:
            return _hybrid(inputs.get("seed"), args, kwargs)
    return _hybrid(inputs.get("seed"), args, kwargs)


def _hybrid(seed, args, kwargs):
    if thf.T0 != 0 or not thf.TERMS <= {"lmf", "u2"}:
        return _general(*args, **kwargs)
    if seed is not None:
        with np.load(seed) as checkpoint:
            d = checkpoint["dm"]
        reconstructed = symmetric.density(d[0, 0].real, d[4, 4].real, d[8, 8].real,
                                          d[4, 5].real, d[0, 8].real)
        # Accept roundoff from the full CPU reduction but preserve broken
        # symmetry in arbitrary seeds by using the complete Hamiltonian.
        if not np.allclose(d, reconstructed, rtol=0, atol=1e-13):
            return _general(*args, **kwargs)
    return _fast(*args, **kwargs)


def solve_gpu(*args, **kwargs):
    """Prefer the all-GPU FP64 iteration for compatible configurations."""
    try:
        return solve_resident(*args, **kwargs)
    except Unsupported:
        return solve_hybrid(*args, **kwargs)


solve_gpu.__signature__ = solve_hybrid.__signature__ = _signature
