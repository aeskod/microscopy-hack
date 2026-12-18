"""A second evaluation of the cubic imaginary-time Fourier integral.

The same cubic spline as in ipt_reference is integrated interval by interval
in dimensionless coordinates. Low modes no longer subtract third derivatives.
"""
import numpy as np
from scipy.interpolate import CubicSpline

from .ipt_reference import Matsubara


class SplineGrid(Matsubara):
    def __init__(self, beta, size):
        super().__init__(beta, size)
        self.h = self.beta/(2*self.size)
        q = self.z*self.h
        power = np.arange(4, dtype=float)[:, None]
        self.phi = np.zeros((4, size), dtype=complex)
        # |q| <= pi. Each remainder is bounded by exp(pi)*pi^45/(45!).
        for j in reversed(range(45)):
            self.phi = 1/(power+j+1)+q*self.phi/(j+1)

    def transform(self, y):
        spline = CubicSpline(self.t, y)
        # NumPy linspace uses a uniform mathematical grid. The variation of
        # adjacent floating-point knots is O(eps) in units of beta.
        coeff = spline.c[::-1]*self.h**np.arange(4)[:, None]
        modes = np.fft.ifft(coeff*self.phase.conj(), axis=1)[:, :self.size]
        return self.beta*np.sum(modes*self.phi, axis=0)
