"""Two-frequency detector for an added bath pole. Energies in units of U."""
from dataclasses import dataclass

import numpy as np

from .atomic_chain import Chain
from .tail_probe import Shell, auxiliary, spectra, stieltjes


def detector(w):
    """w[k] = z^3(σ(z)-C/z-a/z²), z=iR or 3iR. Any real a is allowed."""
    u, v = w
    even = 1.25*(v-u).real
    odd = (1.25/3)*(v-3*u).imag
    return np.array([even+odd, even-odd])


def kernel(x):
    return 10*(x*x+x)/((x*x+1)*(x*x+9))


@dataclass(frozen=True)
class PoleModel:
    flavors: int
    mu: float
    beta: float = 2.
    energy: float = .65
    strength: float = .41

    def add(self, energy, weight, representation="gt"):
        # An uncoupled level can be placed at zero, avoiding artificial conditioning.
        r = float(energy) if weight else 0.
        q = Shell(self.flavors, self.beta, self.mu, max(32., abs(r)), (self.energy, r),
                  (self.strength, weight))
        n, d, c, e, p, b = spectra(q, representation)
        m, x, w = auxiliary(q, n)
        return Solution(q, Chain.build(q.beta, 1., q.mu, q.n), n, d, c, e, p, b, m, x, w)


@dataclass
class Solution:
    q: Shell
    atom: Chain
    n: float
    pair: float
    c: float
    e: np.ndarray
    p: np.ndarray
    b: np.ndarray
    m: float
    x: np.ndarray
    w: np.ndarray

    def predicted(self, sign):
        p = self.q.n-1
        n, d, c = self.n, self.pair, self.c
        if sign == -1:
            n, d = 1-n, 1-2*n+d
        elif sign != 1:
            raise ValueError("Pole must move to one side")
        direct = np.array([c+p*(n-d), p*d])
        approx = np.array([2*c, c*n/(1-n)])
        if not np.isclose(direct[0]-approx[0], p*p*(n*n-d), rtol=0., atol=2.e-13):
            raise ArithmeticError("Inconsistent input moments")
        return direct[::sign], approx[::sign]

    def at(self, z, eta):
        """Direct low-frequency value, two independent routes to the true self-energy."""
        offset = (self.q.n-1)*(self.n-.5)-self.q.mu
        d = z-offset-self.q.delta(z)
        g, b = stieltjes(np.atleast_1d(z), self.e, self.p, self.b)[:, 0]
        exact = b-b*b/(d+b)
        p = self.w@(1/(z-self.x))
        return exact, self.c*p/(1+self.atom.correction(z, self.m, eta)*p), abs(exact-(d-1/g))

    def high(self, r, eta):
        if r <= 0 or not np.isfinite(r):
            raise ValueError("Require positive detector scale")
        z = 1j*r*np.array([1., 3.])
        offset = (self.q.n-1)*(self.n-.5)-self.q.mu
        d = z-offset-self.q.delta(z)
        b, b2 = stieltjes(z, self.e, self.b, self.b*self.e**2)
        leading = z*b2
        baseline = np.array([kernel(self.e/r), kernel(-self.e/r)])@(self.b*self.e**2)
        check = max(abs(detector(leading)-baseline))
        direct = detector(leading-z*(z*b)**2/(d+b))
        # Subtract the polynomial before multiplying by z**3.
        p, p2 = stieltjes(z, self.x, self.w, self.w*self.x**2)
        k = self.x@self.w+p2  # z*(zP-1)
        h = self.atom.bath(z+1j*eta)
        coeff = self.atom.diagonal[1]+self.m
        q = coeff+h
        rest = (z*h+q*(k*(1+z*p)+coeff*z*p))/(1-q*p)
        approx = detector(self.c*(z*p2+rest))
        return direct, approx, check


def one_sided(values, h):
    """At t=0 from t=0,h/8,h/4,h/2,h. Extrapolated estimates, two orders."""
    if not h > 0 or len(values) != 5:
        raise ValueError("Require zero and four dyadic positive steps")
    q = np.asarray(values)
    slope = np.array([(v-q[0])*r/h for v, r in zip(q[1:], [8, 4, 2, 1], strict=True)])
    second = 2*slope[:-1]-slope[1:]
    third = (4*second[:-1]-second[1:])/3.
    return third[0], np.abs(third[0]-third[1]), np.abs(third[0]-second[0])
