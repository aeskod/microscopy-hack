"""First variation of an SU(N) atom with one bath orbital per flavor.

All energies in units of U. The derivative at w=v²=0 is evaluated directly,
including degeneracies. No eigenvectors, small hopping or frequency fit.
"""
from dataclasses import dataclass
from functools import cached_property
from math import comb

import numpy as np
from scipy.special import expit, exprel, hyp1f1


def _multiplicity(p):
    return np.array([comb(p, k) for k in range(p+1)], float)


@dataclass(frozen=True)
class AtomicMirror:
    flavors: int
    beta: float
    mu: float
    bath: float

    def __post_init__(self):
        if (type(self.flavors) is not int or self.flavors < 2 or self.beta <= 0
                or not np.isfinite([self.beta, self.mu, self.bath]).all()):
            raise ValueError("Require at least two flavors, positive temperature and finite energies")

    @cached_property
    def levels(self):
        return np.arange(self.flavors)-(self.flavors-1)/2-self.mu

    @cached_property
    def thermal(self):
        """Gibbs probability per atomic configuration, before multiplicity."""
        q = np.arange(self.flavors+1)-self.flavors/2
        energy = q*(q/2-self.mu)
        t = np.exp(-self.beta*(energy-energy.min()))
        return t/(_multiplicity(self.flavors)@t)

    @cached_property
    def weights(self):
        t = self.thermal
        return _multiplicity(self.flavors-1)*(t[:-1]+t[1:])

    @cached_property
    def n(self):
        n = self.weights@np.arange(self.flavors)/(self.flavors-1)
        if not 0 < n < 1:
            raise ArithmeticError("Atomic occupation rounded to saturation")
        return .5 if self.mu == 0 else n

    @cached_property
    def centered(self):
        return np.arange(self.flavors)-(self.flavors-1)*self.n

    @cached_property
    def variance(self):
        return self.weights@self.centered**2

    @cached_property
    def aux(self):
        return (np.log1p(-self.n)-np.log(self.n))/self.beta

    @cached_property
    def mirrors(self):
        return self.levels[:-1]+self.levels[1:]-self.bath

    @cached_property
    def _channel(self):
        """Entries of the q=1 thermal matrix to order v² in a single channel."""
        t, beta, d = self.thermal, self.beta, self.levels-self.bath
        a0 = t[1:]*expit(beta*self.bath)
        b0 = t[:-1]*expit(-beta*self.bath)
        # Kummer integrals of (1-s) and s against exp(-x*s), 0 <= s <= 1.
        # Factoring out the larger Boltzmann weight avoids growing exponentials.
        x = beta*np.abs(d)
        scale = .5*beta**2*np.maximum(a0, b0)
        first = scale*hyp1f1(1, 3, -x)
        second = scale*hyp1f1(2, 3, -x)
        a2 = np.where(d >= 0, second, first)
        b2 = np.where(d >= 0, first, second)
        off = -(a2+b2)/beta
        return a0, b0, a2, b2, off

    @cached_property
    def statics(self):
        """Derivatives of log Z, occupation, pair probability and variance."""
        p = self.flavors-1
        _, _, a, b, _ = self._channel
        k, count = np.arange(self.flavors), _multiplicity(p)
        dz = self.flavors*(count@(a+b))
        dn = count@((k+1)*a+k*b)-self.n*dz
        pair = count@(k*self.thermal[1:])/p
        dd = count@(k*((k+1)*a+(k-1)*b))/p-pair*dz
        dc = p*((1-2*p*self.n)*dn+(p-1)*dd)
        return dz, dn, dd, dc

    @cached_property
    def _convolution(self):
        """Mirror factor omega and the regular quotient (1-omega)/(R-e)."""
        n, d = self.n, self.beta*(self.bath-self.aux)
        omega = ((1-n)**2*expit(-self.beta*self.bath)
                 + n**2*expit(self.beta*self.bath))/(n*(1-n))
        denom = 1-n+n*np.exp(-d) if d >= 0 else n+(1-n)*np.exp(d)
        return omega, self.beta*(1-2*n)*exprel(-abs(d))/denom

    def response(self, z):
        """Return exact and oracle-IPT derivatives of G off the real axis."""
        z = np.asarray(z, complex)
        if not np.isfinite(z).all() or np.any(z.imag == 0):
            raise ValueError("Require finite non-real frequencies")
        p, r = self.flavors-1, self.bath
        dz, dn, _, dc = self.statics
        a0, b0, a2, b2, off = self._channel
        resolvent = 1/(z[..., None]-self.levels)
        direct = 1/(z-r)
        green = resolvent@self.weights
        # The measured flavor has a free, conditional two-level propagator.
        exact = direct*(resolvent**2@self.weights)-dz*green
        exact += resolvent@(_multiplicity(p)*(a2+b2))
        # All other flavors. Expand the Sylvester resolvent before taking
        # the thermal trace, avoiding divisions by e_k-R at a resonance.
        s, t = resolvent[..., :-1], resolvent[..., 1:]
        mirror = 1/(z[..., None]-self.mirrors)
        same = direct[..., None]
        diff = s-t
        channel = ((a2[:-1]+a2[1:])*t+(b2[:-1]+b2[1:])*s
                   + (off[:-1]+off[1:])*diff*(mirror-same)
                   + ((b0[:-1]+b0[1:])*s-(a0[:-1]+a0[1:])*t)*diff*(mirror+same))
        exact += p*(channel@_multiplicity(p-1))
        # K = G * S_atom. Express G' without introducing poles at zeros of G.
        omega, shift = self._convolution
        k = resolvent@(self.weights*self.centered)
        kernel = shift+2*direct+omega/(z+r-2*self.aux)
        ipt = green**2*(p*dn+direct)+k*(dc*green+k*kernel)/self.variance
        return exact, ipt

    def mirror_weight(self, k):
        """Contribution of mirror k. Add other terms if poles coincide."""
        p = self.flavors-1
        if not 0 <= k < p:
            raise ValueError("Mirror index outside the atomic spectrum")
        d = self.levels[k:k+2]-self.bath
        if np.any(d == 0):
            raise ValueError("Use the full response at a resonant transition")
        a0, b0, *_ = self._channel
        return p*comb(p-1, k)*(b0[k]+a0[k+1])/(d[0]*d[1])**2

    def ipt_mirror_weight(self):
        """Coefficient of the reflected IPT term at 2e-R off atomic poles."""
        d = 2*self.aux-self.bath-self.levels
        if np.any(d == 0):
            raise ValueError("IPT mirror coincides with an atomic transition")
        return self._convolution[0]*(self.weights@(self.centered/d))**2/self.variance

    def direct_pole(self):
        """Order, exact and IPT leading coefficients at R, and gap bound for R != e.

        The order is the power tested, even if a coefficient vanishes.
        Use exactly representable energies for intended pole coincidences.
        """
        p = self.flavors-1
        hit = self.levels == self.bath
        g = hit.astype(float) if hit.any() else 1/(self.bath-self.levels)
        edges = p*_multiplicity(p-1)*self.thermal[1:-1]
        exact = self.weights@g**2+edges@np.diff(g)**2
        for k in np.flatnonzero(self.mirrors == self.bath):
            exact += self.mirror_weight(k)
        mean = self.weights@g
        projection = (self.weights@(self.centered*g))**2/self.variance
        ipt = mean**2+(2+int(self.aux == self.bath))*projection
        f = expit(-self.beta*self.levels)
        bound = p*np.min(-np.diff(f))*(self.weights@(g-mean)**2)
        return (3 if hit.any() else 1), exact, ipt, (bound if self.bath != self.aux else None)
