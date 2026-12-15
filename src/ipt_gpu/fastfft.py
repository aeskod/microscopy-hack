"""Packed FP64 convolution and Hilbert transform for the IPT frequency grid."""
from functools import lru_cache
from pathlib import Path

import cupy as cp
import numpy as np
from cupy.cuda import cufft

from .impurity import _kk_transform


@lru_cache(maxsize=None)
def _kernels(device):
    module = cp.RawModule(code=Path(__file__).with_suffix(".cu").read_text())
    return tuple(module.get_function(name) for name in (
        "pack_spectra", "twiddle_forward", "convolve", "twiddle_inverse", "unpack_spectra",
    ))


class FastFFT:
    """Reusable buffers and graph-capturable FP64 transforms on the active stream.

    Given nonnegative rho and a Fermi occupation f in [0,1], each term
    in the triple convolution is nonpositive after multiplication by
    -pi * 7 * U**2 * dw**2. The Hilbert transform can therefore use its
    spectrum directly. Positive roundoff in the returned imaginary
    part is clipped. Only the central slice [n-1:2*n-1] is written.
    """

    def __init__(self, w, U):
        n = len(w)
        if not 3 <= n <= 4096:
            raise ValueError("FastFFT requires 3 to 4096 frequencies")
        length = 4*n-3
        exponent = (length-1).bit_length()
        # Decompose the FFT in two dimensions so that cuFFT has many
        # independent rows to process in parallel.
        if 8192 < length <= 10240:
            # Covers the 2401-point default without extending to 16384.
            # cuFFT uses a larger batch for the shorter transform.
            a, b = 256, 40
        else:
            a = 1 << ((exponent+1)//2)
            b = 1 << (exponent//2)
        size = a*b
        self.n, self.a, self.b = map(np.int32, (n, a, b))
        self.blocks = ((size+255)//256,)
        self.blocks_n = ((n+255)//256,)
        self.tiles_fwd = ((b+15)//16, (a+15)//16)
        self.tiles_inv = self.tiles_fwd[::-1]
        self.kernels = _kernels(cp.cuda.Device().id)

        twiddle = np.exp((-2j*np.pi/size)*np.arange(a)[:, None]*np.arange(b))
        lag_phase = np.exp((-2j*np.pi/size)*(np.arange(size, dtype=np.int64)*(n-1) % size))
        phase = (-np.pi*7*U**2*(w[1]-w[0])**2/size)*lag_phase
        # At j in [n-1, 2*n-2], all lags to the 3*n-2 convolution
        # samples fit in [-2*n+2, 2*n-2] and are distinct modulo size.
        half_kk = _kk_transform(3*n-2, 2*n-2, size)
        kk = np.r_[half_kk, half_kk[-2:0:-1].conjugate()]
        self.twiddle = cp.asarray(twiddle)
        self.phase = cp.asarray(phase)
        self.kk = cp.asarray(kk)
        self.first = cp.empty((a, b), dtype=np.complex128)
        self.second = cp.empty((b, a), dtype=np.complex128)
        self.third = cp.empty_like(self.second)
        self.re = cp.empty(2*n-1, dtype=np.float64)
        self.im = cp.empty_like(self.re)
        self.plan_a = cufft.Plan1d(a, cufft.CUFFT_Z2Z, b)
        self.plan_b = cufft.Plan1d(b, cufft.CUFFT_Z2Z, a)
        # Warm up both directions before graph capture.
        self.first.fill(0)
        self.second.fill(0)
        for direction in (cufft.CUFFT_FORWARD, cufft.CUFFT_INVERSE):
            self.plan_a.fft(self.second, self.second, direction)
            self.plan_b.fft(self.first, self.first, direction)

    def execute(self, rho, f):
        pack, twiddle_forward, convolve, twiddle_inverse, unpack = self.kernels
        a, b, n = self.a, self.b, self.n
        pack(self.blocks, (256,), (rho, f, n, a, b, self.first))
        self.plan_b.fft(self.first, self.first, cufft.CUFFT_FORWARD)
        twiddle_forward(self.tiles_fwd, (16, 16), (self.first, self.twiddle, a, b, self.second))
        self.plan_a.fft(self.second, self.second, cufft.CUFFT_FORWARD)
        convolve(self.blocks, (256,), (self.second, self.phase, self.kk, a, b, self.third))
        self.plan_a.fft(self.third, self.third, cufft.CUFFT_INVERSE)
        twiddle_inverse(self.tiles_inv, (16, 16), (self.third, self.twiddle, a, b, self.first))
        self.plan_b.fft(self.first, self.first, cufft.CUFFT_INVERSE)
        unpack(self.blocks_n, (256,), (self.first, n, a, b, self.re, self.im))
