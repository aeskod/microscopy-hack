"""Serial FP64 control of the hybrid path. No emulation of GPU reductions."""
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path
from types import FunctionType, ModuleType
from unittest.mock import patch

import numpy as np

GPU = Path(__file__).resolve().parents[1] / "src/ipt_gpu"
PREAMBLE = """
#include <cmath>
#define __device__
#define __forceinline__ inline
#define __shfl_down_sync(mask,x,j) 0
struct float4 {float x,y,z,w;};
struct Index {int x;};
static thread_local Index blockIdx, blockDim{32}, threadIdx{0};
"""
WRAPPER = """
extern "C" void serial(const Orbit* k, int nk, const double* w, int nw,
                       const State* s, const Z* sig, double* out) {
    for(int i=0;i<nw;++i) {
        blockIdx.x=i;
        evaluate<true,double>(k,nk,w,nullptr,nw,s,sig,out);
    }
}
"""


def serial_kernel():
    # One lane visits every orbit. The lane shuffle adds zero.
    source = (GPU / "symmetric.cu").read_text().split("#define PARAMETERS")[0]
    if source.count("j+=32") != 1:
        raise RuntimeError("Unexpected CUDA orbit loop")
    source = source.replace("j+=32", "++j")
    with tempfile.TemporaryDirectory() as directory:
        lib = Path(directory) / "serial.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared", "-x", "c++",
                        "-", "-o", str(lib)], input=PREAMBLE + source + WRAPPER,
                       text=True, check=True)
        fun = ctypes.CDLL(str(lib)).serial
    real = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fun.argtypes = [real, ctypes.c_int, real, ctypes.c_int, real,
                    np.ctypeslib.ndpointer(np.complex128, flags="C_CONTIGUOUS"), real]
    fun.restype = None
    return fun


def build():
    import dmft_ipt
    import thf
    sys.path.insert(0, str(GPU))
    import impurity
    # Only the NumPy helpers in symmetric.py are called.
    with patch.dict(sys.modules, {"cupy": ModuleType("cupy")}):
        import symmetric
    if thf.T0 or thf.TERMS != {"lmf"}:
        raise ValueError("This experiment requires lmf, t0=0")
    kernel = serial_kernel()

    class Serial:
        def __init__(self, ks, weights, h0, w, beta, gc):
            self.k = np.ascontiguousarray(symmetric.orbits(ks, weights))
            self.w, self.gc = w, gc
            self.fdw = -.5*(1 - np.tanh(.5*beta*w)) * (w[1]-w[0])/np.pi

        def green_sum(self, mu, sig, hmf, n, full_c, hk_extra):
            h3, hm, hf, hybrid = hmf
            state = np.array([mu, 0., h3, hm, hf + thf.U*7*n, hybrid, self.gc, thf.M_C] + [0.]*8)
            data = np.empty((len(self.w), 8))
            kernel(self.k, len(self.k), self.w, len(self.w), state, sig, data)
            _, f, _, a, _, e, mx, af = self.fdw @ data
            tail = self.gc / (-np.pi * self.w[0])
            a, e = a + tail, e + tail
            g = data.view(complex)
            return dict(dm=symmetric.density(a, e, f, mx, af), nf=f, nu=8*(a+e+f)-12,
                        Gf=g[:, 0].copy(), Gloc=np.repeat(g[:, [1, 2, 0]], 4, axis=1))

    def solve(*args, **kwargs):
        grid = dmft_ipt.grid(kwargs["wmax"], kwargs["dw"])
        step = impurity.make_ipt(grid, 1/(thf.KB*kwargs["T"]), thf.U, thf.NF)
        env = dict(vars(dmft_ipt), Lattice=Serial, mean_field_terms=symmetric.mean_field,
                   _ipt_consistent=step)
        original = dmft_ipt.solve
        return FunctionType(original.__code__, env, "serial", original.__defaults__)(*args, **kwargs)

    return solve
