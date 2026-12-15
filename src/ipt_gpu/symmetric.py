"""Fast path for the rotation- and valley-symmetric THF model."""
from functools import lru_cache
from pathlib import Path
from threading import local

import cupy as cp
import numpy as np
import thf

_cache = local()
_IDX = np.arange(4)


def density(a, e, f, mx, af):
    dm = np.zeros((12, 12), complex)
    dm.flat[::13] = (a,)*4 + (e,)*4 + (f,)*4
    dm[_IDX + 4, (_IDX ^ 1) + 4] = mx
    dm[_IDX, _IDX + 8] = dm[_IDX + 8, _IDX] = af
    return dm


def mean_field(spins, spin):
    """Restriction of thf.mean_field_terms to the five invariant components."""
    dm = spins[spin]
    a, e, f, af = dm[0, 0].real, dm[4, 4].real, dm[8, 8].real, dm[0, 8].real
    na, ne, nf = 8*a - 4, 8*e - 4, 8*f - 4
    if "lmf" in thf.TERMS:
        h = thf.WAV*nf + thf.V*(na + ne)
        return h, h, -3.5*thf.U + thf.WAV*(na + ne), 0.
    h3 = thf.W1*nf + thf.V*(na + ne)
    hm = thf.W3*nf + thf.V*(na + ne) - thf.J*(f - .5)
    hf = -3.5*thf.U + thf.W1*na + thf.W3*ne - thf.J*(e - .5)
    if "u2" in thf.TERMS:
        hf += 6*thf.U2*nf
    return h3, hm, hf, -thf.W1*af


def orbits(ks, weights):
    # The determinant depends on |k| and cos(3 phi). Combine only symmetry
    # copies, preserving each original quadrature weight, including edges.
    z = ks[:, 0] + 1j*ks[:, 1]
    radius = abs(z)
    phase = np.divide(z, radius, out=np.zeros_like(z), where=radius != 0)
    cos3 = (phase**3).real
    keys = np.round(np.column_stack((radius / radius.max(), cos3)), 12)
    _, idx, groups = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    wk = np.bincount(groups, weights=weights / weights.sum())
    r = radius[idx]
    am = 4*np.pi / (3 * 2 * 1.703 * np.sin(thf.THETA*np.pi/360))
    env = np.exp(-.5*(thf.LAM_AM*am*r)**2)
    return np.column_stack(((thf.VSTAR*r)**2, thf.GAMMA*env, thf.VSTARP*r*env,
                            cos3[idx], wk)).astype(np.float64, copy=False)


@lru_cache(maxsize=None)
def _kernels(device):
    module = cp.RawModule(code=Path(__file__).with_name("symmetric.cu").read_text(),
                          options=("--std=c++17",))
    return tuple(module.get_function(name) for name in ("filling", "advance", "observables"))


def pinned(size):
    return np.frombuffer(cp.cuda.alloc_pinned_memory(size * 8), np.float64, count=size)


class Workspace:
    """One graph per thread and device. The host buffers stay pinned for its lifetime."""

    def __init__(self, ks, weights, w, beta, gc):
        self.nw = len(w)
        self.gc = gc
        self.tail = gc / (-np.pi * w[0])
        self.fdw = -.5*(1 - np.tanh(.5*beta*w)) * (w[1]-w[0])/np.pi
        # Only omit exact zeros of the original, floating-point Fermi weight.
        self.occupied = int(np.flatnonzero(self.fdw)[-1]) + 1
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.host_in = pinned(16 + 2*self.nw)
        self.host_out = pinned(16 + 8*self.nw)
        self.filling, self.advance, self.observables = _kernels(cp.cuda.Device().id)
        with self.stream:
            self.outputs = cp.empty(self.host_out.shape, dtype=np.float64)
            self.partial = cp.empty(self.occupied, dtype=np.float64)
            self.state = self.outputs[:16]
            self.sig = cp.empty(2*self.nw, dtype=np.float64)
            self.values = self.outputs[16:]
            self.k = cp.asarray(orbits(ks, weights))
            self.args = (self.k, np.int32(len(self.k)), cp.asarray(w, dtype=np.float64),
                         cp.asarray(self.fdw))
            self.stream.synchronize()
            self.stream.begin_capture()
            runtime = cp.cuda.runtime
            runtime.memcpyAsync(self.state.data.ptr, self.host_in.ctypes.data, 16*8,
                                runtime.memcpyHostToDevice, self.stream.ptr)
            runtime.memcpyAsync(self.sig.data.ptr, self.host_in.ctypes.data + 16*8, self.sig.nbytes,
                                runtime.memcpyHostToDevice, self.stream.ptr)
            # Most searches terminate within six passes. Remaining passes
            # keep the upstream limit of 32 without bloating every graph.
            for step in range(6):
                self.trial(step)
            self.finish()
            runtime.memcpyAsync(self.host_out.ctypes.data, self.outputs.data.ptr, self.outputs.nbytes,
                                runtime.memcpyDeviceToHost, self.stream.ptr)
            self.graph = self.stream.end_capture()

    def trial(self, step):
        # The last block has up to three spare warps. Bound their writes by
        # the shorter integration buffer, independently of the full spectrum.
        self.filling(((self.occupied+3)//4,), (128,),
                     self.args + (np.int32(self.occupied), self.state, self.sig, self.partial))
        self.advance((1,), (256,), (self.state, self.partial, np.int32(self.occupied),
                                    np.float64(self.tail), np.int32(step)))

    def finish(self):
        self.observables(((self.nw+3)//4,), (128,),
                         self.args + (np.int32(self.nw), self.state, self.sig, self.values))

    def evaluate(self, target, sig, shifts, n, mu, tol, full_c):
        h3, hm, hf, hybrid = shifts
        buf = self.host_in
        buf[:16] = (mu, target, h3, hm, hf + thf.U*7*n, hybrid, self.gc,
                    thf.M_C, tol, 0., 0., 0., 0., 0., 0., 0.)
        buf[16:].view(complex)[:] = sig
        stream = self.stream
        with stream:
            self.graph.launch(stream)
            stream.synchronize()
            if not self.host_out[11]:
                for step in range(6, 32):
                    self.trial(step)
                self.finish()
                self.outputs.get(out=self.host_out, stream=stream)
        mu = self.host_out[0]
        data = self.host_out[16:].reshape(-1, 8)
        if not np.isfinite(data).all() or not np.isfinite(mu):
            raise FloatingPointError("Non-finite symmetry-reduced lattice result")
        _, f, _, a, _, e, mx, af = self.fdw @ data
        a += self.tail
        e += self.tail
        g = data.view(complex)
        out = dict(dm=density(a, e, f, mx, af), nf=f, nu=8*(a+e+f)-12, Gf=g[:, 0].copy())
        if full_c:
            out["Gloc"] = np.repeat(g[:, [1, 2, 0]], 4, axis=1)
        return mu, out


def lattice(ks, weights, h0, w, beta, gc):
    # Reuse allocations and the command graph, never an iteration or solution.
    key = (cp.cuda.Device().id, len(ks), len(w), w[0], beta, gc)
    if key != getattr(_cache, "key", None):
        _cache.workspace = Workspace(ks, weights, w, beta, gc)
        _cache.key = key
    return _cache.workspace


def find_mu(lat, target, sig, Hmf, n, mu0, tol=1e-4, full_c=False, hk_extra=None):
    return lat.evaluate(target, sig, Hmf, n, mu0, tol, full_c)


def ipt_step(Gf, sig, mu, n_weiss, n_target, w, beta, eta, eta_s=0.0):
    from .impurity import make_ipt
    key = (len(w), w[0], beta)
    if key != getattr(_cache, "ipt_key", None):
        _cache.ipt = make_ipt(w, beta, thf.U, thf.NF)
        _cache.ipt_key = key
    return _cache.ipt(Gf, sig, mu, n_weiss, n_target, w, beta, eta, eta_s)
