"""Hybridization functions of the symmetric THF impurity, in meV units."""
import numpy as np
from scipy.special import spence

from .ipt_reference import Matsubara


def hybridization(lat, z, mu_c, gamma, level, sigma):
    """Delta for a static effective f potential level = mu_f - Hartree."""
    f = z + level - sigma
    gf, gc = lat.green(f, z + mu_c + 1j*gamma)
    return f - 1/gf, gf, gc


def bath_second(lat):
    """Constant part of the normalized z^-3 moment of Delta, dimension meV^2."""
    h = lat.h
    v = h[:, :2, 2:]
    a = v @ h[:, 2:, :2]
    b = v @ h[:, 2:, 2:]
    if np.max(abs(b @ h[:, 2:, :2])) > 1e-7:
        raise ValueError("Nonzero first band moment")
    return float(lat.weights @ ((abs(a)**2).sum((1, 2)) +
                 (abs(b)**2).sum((1, 2))) / (2 * lat.variance) - lat.variance)


def damped_tail(mesh):
    """Time transform of -i sign(omega)/(i omega)^2 on 0 <= tau <= beta."""
    w = np.exp(1j * np.pi * mesh.t / mesh.beta)
    odd = (spence(1-w) - spence(1+w)).imag / 2
    odd[[0, -1]] = 0.
    return 2 * mesh.beta / np.pi**2 * odd


def time_bath(lat, beta, mu_c, gamma, level, sigma, moment, intervals=8192):
    """Tabulate -Delta(tau). Use M1/z above the supplied self-energy grid.

    The exact high-frequency expansion starts with A/z - A(mu_c+i Gamma)/z^2
    where A is the average f to c coupling squared. The dissipative part is
    nonanalytic at tau=0. Its series is summed with a dilogarithm.
    """
    if intervals % 2 or intervals < 2*len(sigma):
        raise ValueError("Use an even time grid resolving the input frequencies")
    mesh = Matsubara(beta, intervals // 2)
    z = mesh.z
    ext = moment / z
    ext[:len(sigma)] = sigma
    delta, gf, gc = hybridization(lat, z, mu_c, gamma, level, ext)
    if np.max(delta.imag) >= 0:
        raise ValueError("Noncausal hybridization")
    second = mu_c**2 - gamma**2 + bath_second(lat)
    tau = mesh.tau(delta / lat.variance + 1j*gamma/z**2, -mu_c, second)
    if gamma:
        tau += gamma * damped_tail(mesh)
    bath = -tau * lat.variance
    if np.min(bath) < 0 or not np.isfinite(bath).all():
        raise ValueError("Unphysical time kernel")
    # Bound low-frequency changes from the actual piecewise linear table.
    # The exact integral of the table follows by two integrations by parts.
    slope = np.diff(bath) / mesh.t[1]
    check = (bath[0]+bath[-1] + (np.fft.ifft(slope * mesh.phase.conj())[:mesh.size] *
             intervals * np.expm1(z * mesh.t[1])) / z) / z
    limit = min(len(sigma), 16)
    stats = dict(min_bath=float(bath.min()), delta0_abs=float(abs(delta[0])),
                 bath_mass_error=abs(bath[0]+bath[-1]-lat.variance),
                 low_error=float(abs(check[:limit]-delta[:limit]).max()),
                 table_error=float(abs(check[:len(sigma)]-delta[:len(sigma)]).max()))
    return bath, gf[:len(sigma)], gc[:len(sigma)], stats
