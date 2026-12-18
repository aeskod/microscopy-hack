"""Simultaneous real residual and its differential for scalar lmf IPT.

S, both chemical potentials and the charge partition are independent
coordinates. There is no nested occupation solve in this representation.
"""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import lu_factor, lu_solve
from scipy.special import roots_legendre

from .hexagon_rules import boundary, constants
from .ipt_reference import atomic_inverse, interpolate, moment
from .spline_integral import SplineGrid
from .thf_reference import State


def pack(state):
    return np.r_[40*state.vf, state.mu_c, state.mt, state.sigma.real, state.sigma.imag]


def unpack(x):
    a, b = np.split(x[3:], 2)
    return State(x[0]/40, x[1], x[2], a+1j*b)


def combine(r, s):
    return np.concatenate((np.stack(r, axis=-1), s.real, s.imag), axis=-1)


def variance_lead(model, order=64):
    """L^-2 coefficient for the f-c coupling squared on the triangular mesh."""
    y, w = roots_legendre(order)
    _, p, alpha = constants(model)
    r2 = .75+.25*y*y
    return float(w @ (np.exp(-alpha*r2)*(p*p-alpha*(model.gamma**2+p*p*r2)))/8)


def delta_tau(g, dg, a, b):
    """Batched real differential of the inverse fermionic transform."""
    t = g.t
    r = dg-(a+b/g.z)/g.z**2
    x = (np.fft.fft(r, 2*g.size, axis=-1)*g.phase).real*(2/g.beta)
    return (np.concatenate((x, -x[:, :1]), axis=1) + a*(t/2-g.beta/4) + b*t*(g.beta-t)/4)


def integrate(g, y):
    """SplineGrid.transform with independent rows."""
    cc = CubicSpline(g.t, y, axis=1).c[::-1]
    # CubicSpline places the knot index second, followed by batch indices.
    v = cc.transpose(0, 2, 1)*g.h**np.arange(4)[:, None, None]
    modes = np.fft.ifft(v*g.phase.conj(), axis=-1)[..., :g.size]
    return g.beta*np.sum(modes*g.phi[:, None, :], axis=0)


class Equation:
    """Simultaneous fixed point on a finite grid. Scope: bare atomic convention only."""

    def __init__(self, problem, nu, x):
        if not isinstance(problem.grid, SplineGrid) or problem.convention != "bare" or problem.model.u <= 0:
            raise ValueError("Expected a positive interaction, stable spline and bare atom")
        self.problem, self.nu, self.x = problem, nu, x
        p, grid = problem.model, problem.grid
        z = grid.z
        if x.shape != (2*grid.size+3,) or not np.isfinite(x).all():
            raise ValueError("Incorrect state vector")
        self.state = s = unpack(x)
        self.mu = s.mu_c+p.w*s.vf+p.v*(nu-s.vf)
        self.hf = p.w*(nu-s.vf)
        self.shift = self.mu-self.hf-7*p.u*s.vf/8
        self.f = z+self.shift-s.sigma
        self.c = z+1j*problem.broadening+s.mu_c
        if min(min(self.f.imag), min(self.c.imag)) <= 0:
            raise ArithmeticError("Outside retarded domain")
        self.gf, self.gc = problem.lattice.green(self.f, self.c)
        self.g0 = 1/(1/self.gf+s.sigma-self.shift+s.mt)
        self.n, self.n0 = grid.occ(self.gf), grid.occ(self.g0)
        if not 0 < min(self.n, self.n0) <= max(self.n, self.n0) < 1:
            raise ArithmeticError("Invalid single-flavor occupation")
        self.pair = self.n**2+grid.trace(s.sigma*self.gf)/(7*p.u)
        self.s2 = grid.sigma2(self.g0, s.mt, problem.lattice.variance, p.u)
        self.update = interpolate(z, self.s2, grid.beta, p.u, self.mu, s.mt+self.hf,
                                  self.n, self.pair, self.n0)
        self.r = combine([40*(8*self.n-4-s.vf), 40*(8*self.n-4+16*grid.trace(self.gc)-nu),
                          40*(8*self.n0-4-s.vf)], self.update-s.sigma)
        if not np.isfinite(self.r).all():
            raise ArithmeticError("Nonfinite coupled residual")

    def observables(self):
        p, s, g = self.problem.model, self.state, self.problem.grid
        v = self.problem.lattice.variance+moment(self.n, self.pair, p.u)
        midpoint = -g.beta/np.pi*g.tau(self.gf, -self.shift, self.shift**2+v)[g.size]
        return np.asarray([self.mu, self.n, self.pair, midpoint])


@dataclass
class Perturbation:
    gf: np.ndarray
    gc: np.ndarray
    variance: float

    @classmethod
    def mesh(cls, eq, order=64):
        p = eq.problem.model
        b = boundary(p, eq.f, eq.c, order)
        return cls(b[:, 0], b[:, 1], variance_lead(p, order))


class Differential:
    """Analytic algebra/FFT differential. Only the lattice and atom use centered differences."""

    def __init__(self, eq, step=2.e-5):
        if not 0 < step < .01:
            raise ValueError("Invalid derivative step")
        self.eq = eq
        q = eq.problem
        p, grid = q.model, q.grid
        z = grid.z
        h = step*z.imag

        def lattice(f, c):
            return np.asarray(q.lattice.green(f, c))

        self.df = (lattice(eq.f+h, eq.c)-lattice(eq.f-h, eq.c))/(2*h)
        self.dc = (lattice(eq.f, eq.c+h)-lattice(eq.f, eq.c-h))/(2*h)
        self.atom = (atomic_inverse(z, grid.beta, p.u, eq.mu+step)
                     -atomic_inverse(z, grid.beta, p.u, eq.mu-step))/(2*step)
        self.gt = grid.tau(eq.g0, -eq.state.mt, eq.state.mt**2+q.lattice.variance)

    def apply(self, dx, dnu=0., extra=None):
        """Apply a batch of row directions, broadcasting the same external perturbation."""
        e = self.eq
        p, g, s = e.problem.model, e.problem.grid, e.state
        dx = np.atleast_2d(dx)
        if dx.ndim != 2 or dx.shape[1] != len(e.x):
            raise ValueError("Incompatible tangent")
        dvf, dmc, dmt = dx[:, :3].T
        dvf = dvf/40
        x, y = np.split(dx[:, 3:], 2, axis=1)
        ds = x+1j*y
        dmu = dmc+p.w*dvf+p.v*(dnu-dvf)
        dhf = p.w*(dnu-dvf)
        de = dmu-dhf-7*p.u*dvf/8
        df = de[:, None]-ds
        dgf, dgc = [a*df+b*dmc[:, None] for a, b in zip(self.df, self.dc, strict=True)]
        da = 0.
        if extra is not None:
            dgf += extra.gf
            dgc += extra.gc
            da = extra.variance
        dg0 = e.g0**2*(dgf/e.gf**2-ds+(de-dmt)[:, None])
        dn, dnc, dn0 = [v.real@g.weights for v in (dgf, dgc, dg0)]
        dp = 2*e.n*dn+((dgf*s.sigma+e.gf*ds).real@g.weights)/(7*p.u)
        dt = delta_tau(g, dg0, -dmt[:, None], 2*s.mt*dmt[:, None]+da)
        y = 2*dt*self.gt*self.gt[::-1]+dt[:, ::-1]*self.gt**2
        ds2 = 7*p.u**2*integrate(g, y)
        u2 = 7*p.u**2
        mass = moment(e.n, e.pair, p.u)
        dm = u2*((1-14*e.n)*dn+6*dp)
        q = u2*e.n0*(1-e.n0)
        dq = u2*(1-2*e.n0)*dn0
        denominator = (dq[:, None]/e.s2-q*ds2/e.s2**2-(dmt+dhf)[:, None]+self.atom*dmu[:, None])
        update = e.update/mass*(dm[:, None]-e.update*denominator)
        dy = combine([40*(8*dn-dvf), 40*(8*dn+16*dnc-dnu), 40*(8*dn0-dvf)], update-ds)
        v = 2*e.shift*de+da+dm
        mid = -g.beta/np.pi*delta_tau(g, dgf, -de[:, None], v[:, None])[:, g.size]
        return dy, np.stack((dmu, dn, dp, mid), axis=1)

    def matrix(self, batch=32):
        n = len(self.eq.x)
        if not 1 <= batch <= 256:
            raise ValueError("Invalid batch size")
        mat = np.empty((n, n))
        for i in range(0, n, batch):
            count = min(n-i, batch)
            dx = np.eye(count, n, k=i)
            mat[:, i:i+count] = self.apply(dx)[0].T
        if not np.isfinite(mat).all():
            raise ArithmeticError("Invalid Jacobian")
        return mat

    def response(self, factors, *, dnu=0., extra=None):
        rhs = self.apply(np.zeros_like(self.eq.x), dnu, extra)[0][0]
        dx = lu_solve(factors, -rhs)
        err, dr = self.apply(dx, dnu, extra)
        if not np.isfinite(dr).all() or np.max(abs(err)) > 1.e-8*max(1., np.max(abs(rhs))):
            raise ArithmeticError("Invalid tangent solve")
        return dx, dr[0]


def refine(problem, nu, initial, factors=None, *, tol=3.e-10, maxit=18):
    """Chord iteration with a shared factorization, rebuilding when necessary."""
    eq = Equation(problem, nu, initial)
    calls, updates = 1, 0
    for j in range(maxit+1):
        norm = max(abs(eq.r))
        if norm <= tol:
            if max(eq.state.sigma.imag) > 0:
                raise ArithmeticError("Acausal self energy")
            return eq, dict(calls=calls, refresh=updates, residual=norm)
        if j == maxit:
            break
        if factors is None or j in (5, 11, 15):
            factors = lu_factor(Differential(eq).matrix())
            updates += 1
        dx = lu_solve(factors, -eq.r)
        for mult in (1., .5, .25, .125, .0625):
            try:
                calls += 1
                nxt = Equation(problem, nu, eq.x+mult*dx)
            except (ValueError, ArithmeticError):
                continue
            if max(abs(nxt.r)) < norm:
                eq = nxt
                break
        else:
            if j in (5, 11, 15) or np.max(abs(dx)) < 1.e-10:
                break
            factors = None
    raise ArithmeticError(f"No coupled solution within budget, residual {norm:g}")
