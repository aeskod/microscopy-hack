"""GPU-resident symmetric DMFT + IPT loop for unsmoothed solves.

The equations, diagnostics, RNG consumption and output schema follow the
pinned external/tbg-ipt/src/dmft_ipt.py and ipt.py (MIT, Copyright (c) 2026
Andrey Ustyuzhanin and the tbg-ipt contributors).
"""
from contextlib import nullcontext
from functools import lru_cache
from math import comb
from pathlib import Path
from threading import Lock, local

import cupy as cp
import numpy as np

import dmft_ipt
import thf
from ipt import grid, fermi
from . import newton, symmetric
from .fastfft import FastFFT
from .weiss import Weiss, kernel_names

_cache = local()
# A shared random stream has a serial ordering across all GPU solvers.
# Jobs with their own seeds or fixed mixing do not need to wait.
shared_rng_lock = Lock()
_HEADER = 35  # doubles, matching Run in resident.cu
_LIMIT = 1024
_TRIALS = 6


@lru_cache(maxsize=None)
def _kernels(device, accelerated, guarded):
    code = "\n".join(Path(__file__).with_name(name).read_text()
                     for name in ("symmetric.cu", "weiss.cu", "resident.cu"))
    if accelerated:
        code = "#define LOCAL_SECANT\n" + code
        for name in ("anderson.cu", "newton.cu"):
            code += "\n" + Path(__file__).with_name(name).read_text()
    if guarded:
        code += "\n" + Path(__file__).with_name("guarded.cu").read_text()
    module = cp.RawModule(code=code, options=("--std=c++17",))
    names = ("prepare_diag trial_float step_float begin_final filling advance observables make_base reduce_dm atomic_model "
             "interpolate commit")
    if guarded:
        names += " guarded_advance"
    if accelerated:
        names += " project weights mix_vectors"
    return {name: module.get_function(name) for name in names.split() + (newton.kernel_names if accelerated else kernel_names)}


class Unsupported(ValueError):
    """The input requires the hybrid or general backend."""


class Resident:
    """Fixed buffers and FFT plans referenced by the captured CUDA graph."""

    def __init__(self, sample_len, w, beta, gc, mixed, accelerated, guarded=False):
        self.mixed = mixed
        self.accelerated = accelerated
        self.guarded = guarded
        self.search_limit = 80 if guarded else 32
        self.kernels = _kernels(cp.cuda.Device().id, accelerated, guarded)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.tail = -gc / (np.pi*w[0])
        self.n = n = len(w)
        self.fdw = -fermi(w, beta)*(w[1]-w[0])/np.pi
        self.occ = int(np.flatnonzero(self.fdw)[-1])+1
        self.size = _HEADER + 2*n + _LIMIT
        self.host = symmetric.pinned(self.size + 8*n + 10*_LIMIT)
        with self.stream:
            self.allocate(sample_len, w, beta)
            self.stream.synchronize()
            self.stream.begin_capture()
            self.record()
            self.graph = self.stream.end_capture()
            self.stream.begin_capture()
            self.finish()
            self.final_graph = self.stream.end_capture()

    def allocate(self, sample_len, w, beta):
        n = self.n
        self.buf = cp.empty(len(self.host), dtype='d')
        self.state = self.buf[:_HEADER]
        self.sig = self.buf[_HEADER:_HEADER+2*n].view('D')
        self.alphas = self.buf[_HEADER+2*n:self.size]
        self.vals = self.buf[self.size:self.size+8*n]
        self.hist = self.buf[self.size+8*n:]
        # The speculative tail of an unfinished secant search cannot commit.
        # Give its FFT and Weiss nodes defined inputs even on the first replay.
        self.vals.fill(1.)
        self.p = cp.zeros(20, dtype='d')
        if self.guarded:
            self.bracket = cp.empty(5, dtype='d')  # MuBracket in guarded.cu
        self.partial = cp.empty(self.occ, dtype='d')
        self.w = cp.asarray(w, dtype='d')
        self.k = cp.asarray(symmetric.orbits(*thf.sample_BZ_direct(sample_len)))
        self.lattice = self.k, np.int32(len(self.k)), self.w, cp.asarray(self.fdw)
        self.diag = cp.empty((n, 4), dtype="f")
        self.base = cp.empty(n, dtype='D')
        self.resid = cp.empty(2*((n+31)//32), dtype='d')
        self.rho = cp.zeros(n, dtype='d')
        self.f = cp.asarray(fermi(w, beta))
        halves = .5*np.diff(w)
        weights = np.r_[halves, 0.] + np.r_[0., halves]
        self.occupied = cp.asarray(weights*fermi(w, beta))
        self.scan = (self.base, cp.asarray(weights), self.occupied,
                     cp.asarray(np.linspace(-.8*w[-1], .8*w[-1], 161)),
                     np.int32(n), cp.empty(161, dtype='d'))
        self.log_binom = cp.asarray(np.log([comb(8, k) for k in range(9)]))

        weiss = newton.StagedWeiss if self.accelerated else Weiss
        self.weiss = weiss(self.kernels, self.scan, self.p, self.rho)
        self.fft = FastFFT(w, thf.U)
        if self.accelerated:
            self.next_sig = cp.empty_like(self.sig)
            self.unit = cp.ones_like(self.alphas)
            self.pairs = cp.zeros((4, n, 4), dtype='d')
            self.mix_state = cp.zeros(80, dtype='d')
            self.filter = cp.asarray(1./(1+(w/30.)**2)**2)
            self.dots = cp.empty(4*((n+31)//32), dtype='d')
            # AndersonSettings, in the order declared in anderson.cu.
            self.cfg = cp.asarray([
                15000., 4., 32., 2., .02, 5.,  # density, warmup, cutoff, growth, ridge, weight bound
                .8, .08, 35.,                   # base and minimum damping, charge sensitivity
            ])

    def advance(self, step):
        args = self.state, self.partial, np.int32(self.occ), np.float64(self.tail)
        if self.guarded:
            self.kernels["guarded_advance"]((1,), (256,), args + (
                self.bracket, np.int32(self.search_limit)))
        else:
            self.kernels["advance"]((1,), (256,), args + (np.int32(step),))

    def finish(self):
        k, run, n = self.kernels, self.state, np.int32(self.n)
        k["begin_final"]((1,), (1,), (run,))
        for step in range(self.search_limit):
            k["filling"](((self.occ+3)//4,), (128,), self.lattice + (
                np.int32(self.occ), run, self.sig, self.partial))
            self.advance(step)
        k["observables"](((self.n+3)//4,), (128,), self.lattice + (n, run, self.sig, self.vals))

    def record(self):
        k, run, p, n = self.kernels, self.state, self.p, np.int32(self.n)
        # Resume a long secant search on the next replay. The iteration
        # counter and RNG advance only when a complete step commits.
        trial = self.lattice + (np.int32(self.occ), run, self.sig, self.partial)
        obs = self.lattice + (n, run, self.sig, self.vals)
        for _ in range(_TRIALS):
            if self.mixed:
                k["prepare_diag"](((n+31)//32,), (32,), (run, self.w, self.sig, n, self.diag))
                k["trial_float"](((self.occ+3)//4,), (128,), trial + (self.diag,))
            else:
                k["filling"](((self.occ+3)//4,), (128,), trial)
            self.advance(-1)
        if self.mixed:
            k["step_float"](((self.n+3)//4,), (128,), obs + (self.diag,))
        else:
            k["observables"](((self.n+3)//4,), (128,), obs)
        k["make_base"](((n+31)//32,), (32,), (run, self.vals, self.sig, n, self.base))
        k["reduce_dm"]((6,), (256,), (self.vals, self.lattice[3], self.occupied, self.sig, n, run, p))
        k["atomic_model"]((1,), (32,), (run, p, self.log_binom))
        self.weiss.record()
        self.fft.execute(self.rho, self.f)
        out, alpha = self.sig, self.alphas
        if self.accelerated:
            out, alpha = self.next_sig, self.unit
            cp.copyto(out, self.sig)
        k["interpolate"](((n+31)//32,), (32,), (run, p, self.w, self.fft.re, self.fft.im, n,
                                              out, alpha, self.resid))
        if self.accelerated:
            k["project"](((n+31)//32,), (32,), (run, p, self.sig, out, n, self.pairs, self.filter, self.dots))
            k["weights"]((1,), (32,), (run, p, self.mix_state, self.dots, np.int32((n+31)//32),
                                       self.alphas, self.cfg))
        k["commit"]((1,), (32,), (run, p, self.alphas, self.resid,
                                  np.int32(len(self.resid)//2), self.hist))

        if self.accelerated:
            k["mix_vectors"](((n+127)//128,), (128,), (run, self.mix_state, self.pairs, n, self.sig, self.alphas))

    def execute(self, maxit):
        stream = self.stream
        rt = cp.cuda.runtime
        with stream:
            rt.memcpyAsync(self.buf.data.ptr, self.host.ctypes.data, (self.size-_LIMIT+maxit)*8,
                           rt.memcpyHostToDevice, stream.ptr)
            remaining = ((self.search_limit + _TRIALS - 1) // _TRIALS) * maxit
            while remaining:
                batch = min(remaining, 6 if self.accelerated else 12)
                for _ in range(batch):
                    self.graph.launch(stream)
                remaining -= batch
                rt.memcpyAsync(self.host.ctypes.data, self.buf.data.ptr, _HEADER*8,
                               rt.memcpyDeviceToHost, stream.ptr)
                stream.synchronize()
                if self.host[11] == 2:
                    break
            else:
                raise RuntimeError("CUDA solver exceeded its iteration budget")
            it = int(self.host[14])
            if self.host[16]:
                if self.host[16] == 4:
                    raise FloatingPointError("Filling search failed before IPT update")
                if self.host[16] == 1:
                    raise ValueError("mu~ not bracketed on frequency grid")
                raise FloatingPointError("Non-finite IPT update or failed root search")
            self.final_graph.launch(stream)
            length = self.size + 8*self.n + 10*it
            rt.memcpyAsync(self.host.ctypes.data, self.buf.data.ptr, length*8,
                           rt.memcpyDeviceToHost, stream.ptr)
            stream.synchronize()
            if self.guarded and (self.host[16] or self.host[11] != 1):
                raise FloatingPointError("Final filling search failed")
        return it


def _grid(T, wmax, dw, eta_s, maxit):
    if thf.T0 or not thf.TERMS <= {"lmf", "u2"} or eta_s or not 1 <= maxit <= _LIMIT:
        raise Unsupported("Resident mode needs symmetric lmf/u2 or default terms, T0=eta_s=0, 1..1024 iterations")
    beta = 1./(thf.KB*T)
    w = grid(wmax, dw)
    n = len(w)
    if not 3 <= n <= 4096:
        raise Unsupported("Resident solver requires 3 to 4096 frequencies")
    return w, beta


def _initialize(ws, nu, seed, w, beta, gamma_c, maxit, tol_sig, tol_dm, eta):
    n = len(w)
    if seed is None:
        nf, mu = .5+nu/8, 0.
        dm = (.5, .5, nf, 0., 0.)
        sig = -1j*gamma_c
    else:
        # In a continuation the previous result is already on the host.
        with (nullcontext(seed) if isinstance(seed, dict) else np.load(seed)) as r:
            d = r["dm"]
            if d.shape != (12, 12):
                raise ValueError("Invalid checkpoint density dimensions")
            dm = (d[0,0].real, d[4,4].real, d[8,8].real, d[4,5].real, d[0,8].real)
            if not np.allclose(d, symmetric.density(*dm), atol=1e-13, rtol=0):
                raise Unsupported("Asymmetric seed")
            sig, mu, sw = r["sig"], float(r["mu"]), r["w"]
            if sw.shape != w.shape or not np.allclose(sw, w) or sig.shape != w.shape:
                raise ValueError("seed grid mismatch")
            if not np.isfinite(sig).all() or not np.isfinite(mu):
                raise ValueError("Non-finite checkpoint")
        nf = dm[2]
    h3, hm, hf, af = symmetric.mean_field({"up": symmetric.density(*dm)}, "up")
    lmf = "lmf" in thf.TERMS
    w1, w3, j = (thf.WAV, thf.WAV, 0.) if lmf else (thf.W1, thf.W3, thf.J)
    u2 = thf.U2 if not lmf and "u2" in thf.TERMS else 0.
    b = ws.host
    b[:_HEADER] = (mu, nu, h3, hm, hf+thf.U*7*nf, af, gamma_c, thf.M_C, 1e-4,
                   0., 0., 0., 0., 0., 0., 0., 0., maxit, tol_sig, tol_dm, eta, beta,
                   thf.U, thf.V, w1, w3, j, u2, ws.tail, *dm, lmf)
    b[_HEADER:_HEADER+2*n].view(complex)[:] = sig
    return b[_HEADER+2*n:_HEADER+2*n+maxit]


def _result(ws, it, w, beta, T, sample_len, gamma_c, eta, eta_s, amix, tol_sig, tol_dm, verbose):
    b, n = ws.host, len(w)
    hist = b[ws.size+8*n:ws.size+8*n+it*10].reshape(-1,10).copy()
    vals = b[ws.size:ws.size+8*n].reshape(-1,8)
    if not (np.isfinite(vals).all() and np.isfinite(hist).all() and np.isfinite(b[:_HEADER+2*n]).all()):
        raise FloatingPointError("Non-finite resident result")
    g = vals.view(complex)
    if verbose:
        for h in hist:
            print(f"it {int(h[0]):3d} mu {h[1]:8.3f} nf {h[3]:.4f} dSig {h[7]:.2e} dDM {h[8]:.2e} nu {h[9]:.4f}")
    return dict(w=w, sig=b[_HEADER:_HEADER+2*n].view(complex).copy(), dm=symmetric.density(*b[29:34]),
                mu=float(b[0]), nf=float(b[31]), nu=float(b[12]), Gloc=np.repeat(g[:,[1,2,0]],4,axis=1),
                Gf=g[:,0].copy(), eta=eta, eta_s=eta_s, amix=np.array(amix),
                terms=np.array(sorted(thf.TERMS), dtype=str), U=thf.U, U2=thf.U2, T=T,
                params_file=thf.PARAMS_FILE, params_json=thf.PARAMS_JSON, theta=thf.THETA,
                W1=thf.W1, W3=thf.W3, V=thf.V, J=thf.J, beta=beta, sample_len=sample_len,
                gamma_c=gamma_c, hist=hist, converged=bool(hist[-1,7]<tol_sig and hist[-1,8]<tol_dm))


def solve_resident(nu, T=11.6, sample_len=6, wmax=300., dw=.25, gamma_c=1., mix=.3,
                   maxit=60, tol_sig=5e-3, tol_dm=5e-4, seed=None, eta=None, verbose=True,
                   amix=(.05,.2), eta_s=0., rng_seed=None, *, mixed=False, _accelerated=False, guarded=False):
    """Solve the symmetric model. Mixed mode uses FP32 only inside lattice iterations."""
    w, beta = _grid(T, wmax, dw, eta_s, maxit)
    eta = dw if eta is None else eta
    if guarded and (mixed or _accelerated):
        raise Unsupported("Guarded filling search requires FP64")
    key = (cp.cuda.Device().id, sample_len, wmax, dw, beta, gamma_c, mixed, _accelerated, guarded)
    if getattr(_cache, "key", None) != key:
        _cache.ws = Resident(sample_len, w, beta, gamma_c, mixed, _accelerated, guarded)
        _cache.key = key
    ws = _cache.ws
    alphas = _initialize(ws, nu, seed, w, beta, gamma_c, maxit, tol_sig, tol_dm, eta)
    if guarded and mix <= 0:
        # Independent of the order and iteration count of earlier points.
        bits = int(np.float64(nu if nu else 0.).view(np.uint64))
        rng_seed = np.random.SeedSequence([bits, 1 if rng_seed is None else rng_seed])
    shared = mix <= 0 and rng_seed is None
    with (shared_rng_lock if shared else nullcontext()):
        if mix > 0:
            alphas[:] = mix
        else:
            # Generate a prospective sequence without ever rewinding the
            # process RNG. Only completed updates consume a draw.
            gen = np.random.default_rng(0 if shared else rng_seed)
            if shared:
                gen.bit_generator.state = dmft_ipt.rng.bit_generator.state
            alphas[:] = gen.uniform(*amix, size=maxit)
        try:
            it = ws.execute(maxit)
        finally:
            if shared:
                dmft_ipt.rng.uniform(*amix, size=int(ws.host[14]))
    result = _result(ws, it, w, beta, T, sample_len, gamma_c, eta, eta_s, amix, tol_sig, tol_dm, verbose)
    if guarded:
        if abs(result["nu"]-nu) >= 1e-4 or np.any(abs(result["hist"][:, 9]-nu) >= 1e-4):
            raise FloatingPointError("Filling outside tolerance")
        result["guarded"] = True
    return result


def solve_accelerated(*args, **kwargs):
    """Opt in to Anderson acceleration of the mixed lattice solver."""
    return solve_resident(*args, **kwargs, mixed=True, _accelerated=True)
