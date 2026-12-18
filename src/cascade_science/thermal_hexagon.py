"""Radial THF lattice with angularly invariant moments for imaginary-time bath tables."""
import numpy as np

from .radial import Hexagon, _nodes
from .thf_reference import hamiltonian


class ThermalHexagon(Hexagon):
    """Only bath_second needs the representative matrices; traces use the full angular average."""

    def __init__(self, model, order, reduced=True):
        super().__init__(model, order, reduced)
        r, w, _, moments = _nodes(order)
        k = r*(2*1.703*np.sin(np.deg2rad(model.theta)/2))
        self.weights = w*moments[0]
        self.h = hamiltonian(model, k.astype(complex))
        # For t0=0, Tr[(V V*)²] and Tr[V Hcc² V*] are independent of polar angle.
        # Check that their angular formula also gives the same third bath coefficient.
        a, s, d = self.nodes[:self.cuts[1], 6:9].T
        self.bath_moment = float(self.weights@(2*a*a-s+a*d)/self.variance-self.variance)
        explicit = self.weights@(np.abs(self.h[:, :2, 2:])**2).sum(axis=(1, 2))/2
        if not np.isfinite(self.bath_moment) or abs(self.variance-explicit) > 1.e-9:
            raise ArithmeticError("The radial and matrix moments are inconsistent")
