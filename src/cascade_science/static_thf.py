"""Thermodynamics of a split charge cell in equilibrium with itinerant THF bands.

One cell, relative charges, meV, Å. The scalar λ is the c Fermi level in
the traceless matrix excluding all common Hartree shifts. The private
field μ_f has the opposite subsystem's Hartree term removed.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq, root
from scipy.special import expit

from .strained_atom import Quartets

KB = .08617333262
I2 = np.eye(2, dtype=complex)
X = np.array([[0., 1.], [1., 0.]])
Y = np.array([[0., -1j], [1j, 0.]])
Z = np.diag([1., -1.])
D = np.diag([1., 1., -1., -1.])


@dataclass(frozen=True)
class Material:
    theta: float = 1.05
    a: float = 2.46
    strain: float = .001
    poisson: float = .16
    u: float = 23.095
    wa: float = 17.41
    wb: float = 20.12
    l: float = 4*np.pi*60*4*.0067
    v: float = -4303.
    m: float = 3.697
    c: float = -8750.
    cp: float = 2050.
    mp: float = -4580.
    mf: float = 4380.
    s: int = 1

    @property
    def w(self):
        return (self.wa+self.wb)*.5

    @property
    def d(self):
        return (self.wa-self.wb)*.5

    @property
    def minus(self):
        return -(1+self.poisson)*self.strain*.5

    @property
    def plus(self):
        return -(1-self.poisson)*self.strain*.5

    @property
    def splitting(self):
        return abs(self.mf*self.minus)

    @property
    def radius(self):
        return 8*np.pi/(3*self.a)*np.sin(np.deg2rad(self.theta)/2)

    @property
    def density(self):
        return 100*(2*np.sin(np.deg2rad(self.theta)/2)/self.a)**2*2/np.sqrt(3)


def matrices(p, k, valley=1):
    """Two doublets ordered A, B. A spin factor is external to this matrix."""
    if valley not in (-1, 1) or p.s not in (-1, 1):
        raise ValueError("Invalid valley or strain convention")
    a = p.s*valley*p.minus*Y
    h = np.zeros((len(k), 4, 4), complex)
    h[:, :2, :2] = p.c*a
    h[:, 2:, 2:] = p.m*X+p.mp*valley*p.plus*Y
    h[:, :2, 2:] = p.v*(valley*k.real[:, None, None]*I2+1j*k.imag[:, None, None]*Z)-p.cp*a
    h[:, 2:, :2] = h[:, :2, 2:].conj().swapaxes(-1, -2)
    return h


def hex_rule(p, order):
    """Six triangles, composite radial Gauss integration resolving Γ."""
    if type(order) is not int or order < 2:
        raise ValueError("Specify a positive quadrature order of at least two")
    z, weight = np.polynomial.legendre.leggauss(order)
    z, weight = (z+1)*.5, weight*.5
    panel = np.array([0., .065, .135, .21, .3, .46, .69, 1.])
    r = (panel[:-1, None]+np.diff(panel)[:, None]*z).ravel()
    wr = 2*r*(np.diff(panel)[:, None]*weight).ravel()
    edge = 1j*p.radius*np.exp((1j*np.pi/3)*np.arange(6))
    base = np.outer(edge, 1.-z)+np.outer(np.roll(edge, -1), z)
    k = np.outer(r, base).ravel()
    mass = np.outer(wr, np.tile(weight/6, 6)).ravel()
    return k, mass


@dataclass(frozen=True)
class Itinerant:
    y: float
    m: float
    omega: float
    entropy: float
    chi: float
    cross: float
    bound: float


def responses(e, imbalance, mass, b, t):
    """Occupation, doublet imbalance, grand potential and charge derivatives."""
    z = (e-b)/t
    f = expit(-z)
    # The grand potential is centered relative to half occupation of each orbital.
    distance = abs(z)
    a = np.log1p(np.exp(-distance))
    chi = expit(-distance)*expit(distance)/t
    # Upper bound on the susceptibility of D. The divided difference of f
    # is at most the arithmetic mean of q at either endpoint (see report).
    q = np.full_like(z, .25/t)
    np.divide(np.tanh(.5*distance), 2*t*distance, out=q, where=distance > 0)
    return Itinerant(float(mass@(f-.5)), float(mass@((f-.5)*imbalance)),
                     float(-t*(mass@(a+.5*distance))),
                     float(mass@(a+distance*expit(-distance))), float(mass@chi),
                     float(mass@(chi*imbalance)), float(mass@q))


@dataclass(frozen=True)
class Solution:
    nu: float
    temp: float
    x: float
    y: float
    imbalance: float
    a: float
    b: float
    mu: float
    observable: float
    sf: float
    sc: float
    free: float
    charge: float
    force: float
    curvature_lower: float
    calls: int


class Static:
    def __init__(self, p=Material(), order=10):
        self.p = p
        if not np.isfinite(list(vars(p).values())).all() or not (0 < p.theta < 10 and p.a > 0):
            raise ValueError("Unphysical material or units")
        self.order = order
        k, weight = hex_rule(p, order)
        self.h = matrices(p, k)
        self.mass = 4.*np.repeat(weight, 4)

    def modes(self, x):
        e, vectors = np.linalg.eigh(self.h+(self.p.d*x)*D)
        imbalance = 2*np.sum(abs(vectors[:, :2])**2, axis=1)-1
        return e.ravel(), imbalance.ravel()

    def bands(self, x, b, t):
        return responses(*self.modes(x), self.mass, b, t)

    def constrained(self, nu, temp, x):
        """Canonical free energy at fixed partition x; independent of the root solver."""
        p, t, y = self.p, KB*temp, nu-x
        if abs(x) > 4 or abs(y) >= 8 or temp <= 0:
            raise ValueError("Invalid charges or temperature")
        cell = Quartets(t, p.u, p.splitting).fixed(x)
        e, m = self.modes(x)
        width = max(abs(e))+80*t
        b = brentq(lambda z: self.mass@(expit((z-e)/t)-.5)-y, -width, width)
        band = responses(e, m, self.mass, b, t)
        return cell.free+band.omega+b*y+p.w*x*y+.5*p.l*y*y

    def solve(self, nu, temp, *, guess=None):
        """Solve the coupled charge and equal-chemical-potential equations.

        The lower curvature test concerns the partition at this solution.
        Global branches must be checked separately.
        """
        if not (np.isfinite(temp) and temp > 0 and abs(nu) <= 4):
            raise ValueError("Use finite T > 0 and |nu| <= 4")
        p, t = self.p, KB*temp
        cell = Quartets(t, p.u, p.splitting)
        calls = 0

        @lru_cache(maxsize=2)
        def state(a, b):
            nonlocal calls
            calls += 1
            f = cell.field(a)
            c = self.bands(f.x, b, t)
            return f, c

        def residual(ab):
            a, b = ab
            f, c = state(a, b)
            return np.array([f.x+c.y-nu,
                             (a-b+p.d*c.m+(p.w-p.l)*(nu-f.x)-p.w*f.x)/20])

        def jac(ab):
            f, c = state(*ab)
            dx = f.variance/t
            # Omit the small inter-doublet polarization term only in the
            # preconditioner. The residual always contains the full matrix.
            return np.array([[(1-p.d*c.cross)*dx, c.chi],
                             [(1+(p.l-2*p.w)*dx)/20, (p.d*c.cross-1)/20]])

        if guess is None:
            a = cell.fixed(np.clip(nu, -3.96, 3.96)).mu
            guess = (a, a-p.w*nu)
        z = root(residual, guess, jac=jac, tol=2.e-11)
        if max(abs(residual(z.x))) > 1.e-10:
            z = root(residual, [nu*p.u, nu*(p.u-p.w)], method="lm", tol=1.e-12)
        a, b = z.x
        f, c = state(a, b)
        x, y = f.x, c.y
        mu = b+p.w*x+p.l*y
        force = a+p.w*y+p.d*c.m-mu
        free = f.free+c.omega+b*y+p.w*x*y+.5*p.l*y*y
        curv = t/f.variance+(1.-p.d*c.cross)**2/c.chi+p.l-2*p.w-p.d**2*c.bound
        if (not np.isfinite([x, y, mu, force, free, curv]).all()
                or abs(x+y-nu) > 1.e-9 or abs(force) > 1.e-8 or curv <= 0):
            raise ArithmeticError(f"Uncertified local solution at {nu}, {temp}: {z.message}")
        return Solution(nu, temp, x, y, c.m, a, b, mu, mu-p.l*nu, f.entropy, c.entropy,
                        free, x+y-nu, force, curv, calls)
