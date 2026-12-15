"""FP64 real-axis IPT with precomputed transforms for a fixed frequency grid."""

from functools import lru_cache

import numpy as np
from numba import njit
from scipy.fft import irfft, next_fast_len, rfft
from scipy.optimize import brentq
from scipy.signal import hilbert

from ipt import a_coeff, atomic, b_func, fermi


@njit(cache=True, fastmath={"reassoc", "contract"}, error_model="numpy")
def _occupation_at(shift, real, broadening, weights, fermi_weights):
    total = 0.0
    occupied = 0.0
    for i in range(len(real)):
        x = real[i] + shift
        y = broadening[i]
        rho = max(y / (x * x + y * y), 0.0)
        occupied += rho * fermi_weights[i]
        total += rho * weights[i]
    return occupied / max(total, np.pi * 1e-12)


@njit(cache=True)
def _bracket(xs, order, target, real, broadening, weights, fermi_weights):
    values = np.empty(len(xs))
    tested = np.zeros(len(xs), dtype=np.bool_)
    for i in order:
        for j in range(i, i + 2):
            if not tested[j]:
                values[j] = _occupation_at(xs[j], real, broadening, weights, fermi_weights) - target
                tested[j] = True
        if np.sign(values[i]) != np.sign(values[i + 1]):
            return i, 0.0, 0.0
    return -1, values.min() + target, values.max() + target


@njit(cache=True, error_model="numpy")
def _atomic_green(w, eta, weights, poles):
    real = np.zeros(len(w))
    imag = np.zeros(len(w))
    for weight, pole in zip(weights, poles):
        for i in range(len(w)):
            x = w[i] - pole
            factor = weight / (x * x + eta * eta)
            real[i] += x * factor
            imag[i] -= eta * factor
    return real + 1j * imag


@njit(cache=True, fastmath={"contract"})
def _convolve_spectra(plus, minus, reversal):
    for i in range(len(plus)):
        p, m = plus[i], minus[i]
        plus[i] = (p * p * m.conjugate() + m * m * p.conjugate()) * reversal[i]
    return plus


def _kk_transform(signal_size, max_lag, fft_size):
    # Sample the same circular Hilbert impulse response used by kk_real's
    # two-sided padding. Only lags needed for the returned slice are used.
    impulse = np.zeros(5 * signal_size)
    impulse[0] = 1.0
    response = -hilbert(impulse).imag
    kernel = np.zeros(fft_size)
    kernel[:max_lag + 1] = response[:max_lag + 1]
    kernel[-max_lag:] = response[-max_lag:]
    return rfft(kernel)


def make_ipt(w, beta, U, NF):
    """Return an IPT step with the signature of ``dmft_ipt._ipt_consistent``."""
    grid = np.asarray(w)
    size = len(grid)
    dw = grid[1] - grid[0]
    step_widths = np.diff(grid) * 0.5
    weights = np.r_[step_widths, 0.0] + np.r_[0.0, step_widths]
    f = fermi(grid, beta)
    fermi_weights = weights * f
    empty = 1 - f
    # The original scan chooses the sign change with the closest left endpoint.
    # Stable sorting preserves the original scan order when distances are tied.
    shifts = np.linspace(-0.8 * grid[-1], 0.8 * grid[-1], 161)
    bracket_order = np.argsort(np.abs(shifts[:-1]), kind="stable")

    scale = U ** 2 * (NF - 1)
    second_order_size = 3 * size - 2
    keep = slice(size - 1, 2 * size - 1)
    convolution_size = next_fast_len(second_order_size, real=True)
    kk_size = next_fast_len(4 * size - 3, real=True)
    second_order_kk = _kk_transform(second_order_size, 2 * (size - 1), kk_size)
    reversal = np.zeros(size)
    reversal[-1] = 1
    reversal_fft = rfft(reversal, n=convolution_size) * (-np.pi * scale * dw ** 2)
    holes_per_state = np.arange(NF, -1, -1) / NF

    @lru_cache(maxsize=1)
    def atomic_terms(mu, eta):
        at = atomic(mu, beta, U, NF)
        z = grid + 1j * eta
        # In the nearly saturated shell, the atomic self-energy is small
        # enough for summation changes to amplify rounding in the subtraction.
        if min(at["n"], holes_per_state @ at["p"]) < 1e-4:
            return z, None
        green = _atomic_green(grid, eta, at["wts"], at["poles"])
        sigma = z + mu - U * (at["n"] - 0.5) * (NF - 1) - 1.0 / green
        return z, (0.25 * a_coeff(at["n"], at["nn"], 0.5, NF)) / sigma

    @lru_cache(maxsize=4)
    def smoothing(eta):
        n = next_fast_len(2 * size - 1, real=True)
        offsets = np.arange(1, size) * dw
        kernel = np.zeros(n)
        lorentz = eta / np.pi / (offsets ** 2 + eta ** 2) * dw
        kernel[0] = eta / np.pi / eta ** 2 * dw
        kernel[1:size] = lorentz
        kernel[-(size - 1):] = lorentz[::-1]
        return rfft(kernel), _kk_transform(size, size - 1, n), n

    def step(Gf, sig, mu, n_weiss, n_target, w, beta, eta, eta_s=0.0):
        if beta != beta_grid or (w is not grid and not np.array_equal(w, grid)):
            return make_ipt(w, beta, U, NF)(Gf, sig, mu, n_weiss, n_target, w, beta, eta, eta_s)

        base = 1.0 / Gf - mu + U * (n_weiss - 0.5) * (NF - 1) + sig
        real = np.ascontiguousarray(base.real)
        # Negative spectral weight is discarded by the reference on the real axis.
        broadening = np.ascontiguousarray(base.imag)
        i, minimum, maximum = _bracket(shifts, bracket_order, n_target, real, broadening, weights, fermi_weights)
        if i < 0:
            raise ValueError(f"mu~ not bracketed: n0 range [{minimum:.3f},{maximum:.3f}] target {n_target:.3f}")
        occupation_args = (real, broadening, weights, fermi_weights)
        mut = brentq(lambda m: _occupation_at(m, *occupation_args) - n_target, shifts[i], shifts[i + 1], xtol=1e-7)
        rho0 = np.maximum(-np.imag(1.0 / (base + mut)) / np.pi, 0.0)
        n0 = (rho0 @ fermi_weights) / (rho0 @ weights)
        nn = n_target ** 2 - (np.imag(sig * Gf) @ fermi_weights) / (np.pi * U * (NF - 1))
        a = (n_target + (NF - 2) * nn - (NF - 1) * n_target ** 2) / (n0 * (1 - n0))
        z, atomic_ratio = atomic_terms(mu, eta)
        if atomic_ratio is None:
            b = b_func(grid, mu, mut, n0, beta, U, NF, eta)
        else:
            n_variance = n0 * (1 - n0)
            b = 1.0 / (scale * n_variance / (z + mut)) - atomic_ratio / n_variance

        plus, minus = rfft(np.stack((rho0 * f, rho0 * empty)), n=convolution_size)
        convolution = _convolve_spectra(plus, minus, reversal_fft)
        im = irfft(convolution, n=convolution_size)[:second_order_size]
        np.minimum(im, 0.0, out=im)
        transformed = rfft(im, n=kk_size)
        transformed *= second_order_kk
        re = irfft(transformed, n=kk_size)[keep]
        s2 = re + 1j * im[keep]
        result = a * s2 / (1 - b * s2)
        np.minimum(result.imag, -1e-6, out=result.imag)
        if not np.all(np.isfinite(result)):
            raise FloatingPointError(f"non-finite IPT self-energy (mu {mu:.2f}, n0 {n0:.4f}, a {a:.3g})")

        if eta_s > 0:
            lorentz, kk, n = smoothing(eta_s)
            im = irfft(rfft(result.imag, n=n) * lorentz, n=n)[:size]
            np.minimum(im, -1e-6, out=im)
            result = irfft(rfft(im, n=n) * kk, n=n)[:size] + 1j * im
        return result, dict(mut=mut, n0=n0, nn=nn, a=a)

    beta_grid = beta
    return step
