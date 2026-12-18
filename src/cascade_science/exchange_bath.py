"""A causal two-scale approximation based on the projected many-body resolvent.

Finite particle-hole symmetric bath with two energies +/- D v²/U.
The principal solver retains the entire projected resolvent. The optional
continued fraction is a deliberately tested approximation to the complement.
No measured full-impurity quantities enter the construction.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

from .three_site import Spectrum


@dataclass(frozen=True)
class Memory:
    reference: Spectrum
    w: float
    poles: np.ndarray  # positive one per pair, including zero when present
    residues: np.ndarray
    last_norm: float

    def exact(self, omega):
        """Full projected memory, without the Lanczos approximation."""
        z = np.asarray(omega, complex)
        g = z/(z**2-self.reference.width**2)
        return z/self.w-g-1/self.reference.green(z)

    def evaluate(self, omega):
        z = np.asarray(omega, complex)[..., None]
        return (z/(z**2-self.poles**2)) @ self.residues


def memory(s, steps=48):
    """Lanczos in the orthogonal complement of all bath orbitals and f_eff.

    Particle-hole symmetry sets the diagonal to zero. The positive and negative
    nodes are combined after a check on the symmetric tridiagonal eigensolver.
    The caller must check against the full transform on the frequencies used.
    """
    if s.t is not None or s.modes is None or not isinstance(steps, int) or not 1 <= steps <= 256:
        raise ValueError("Projected spectrum and a valid step count required")
    w = s.weights.sum()
    basis = s.modes.copy()
    basis[0] /= np.sqrt(w)
    energy = s.poles
    if not np.allclose(basis @ basis.T, np.eye(3), atol=5.e-12, rtol=0):
        raise ArithmeticError("Effective and bath vectors must be orthonormal")
    if (np.linalg.norm(energy*basis[1]-s.width*basis[2]-s.modes[0]) > 1.e-10 or
            np.linalg.norm(energy*basis[2]-s.width*basis[1]) > 1.e-10):
        raise ArithmeticError("Effective equation of motion failed")

    def project(x):
        return x-(basis @ x) @ basis

    start = project(energy*basis[0])
    norm = np.linalg.norm(start)
    if norm < 1.e-11:
        return Memory(s, w, np.array([]), np.array([]), norm)
    current = start/norm
    off = []
    # Reorthogonalization against the three protected modes is essential.
    # Near-invariant Krylov spaces may lose PH symmetry; project onto their
    # symmetric Jacobi matrix and test the numerical error on the full transform.
    previous = np.zeros_like(current)
    residual = 0.
    for i in range(steps):
        nxt = project(energy*current)
        if i:
            nxt -= off[-1]*previous
        residual = np.linalg.norm(nxt)
        if residual < 2.e-10 or i+1 == steps:
            break
        previous, current = current, nxt/residual
        off.append(residual)
    nodes, vectors = eigh_tridiagonal(np.zeros(len(off)+1), np.asarray(off, float))
    if not np.allclose(nodes, -nodes[::-1], rtol=1.e-10, atol=1.e-10):
        raise ArithmeticError("Paired eigenvalues of the Jacobi matrix were lost")
    half = len(nodes)//2
    poles = np.abs(nodes[half:])
    masses = vectors[0]**2*(norm**2/w)
    residues = masses[half:].copy()
    if half:
        residues[-half:] += masses[:half][::-1]
    if len(nodes) % 2:
        poles[0] = 0.
    return Memory(s, w, poles, residues, residual)


@dataclass(frozen=True)
class LanczosPrediction:
    memory: Memory
    t: float
    x: float
    y: float
    mass: float
    poles: np.ndarray
    residues: np.ndarray

    def sigma(self, z):
        z = np.asarray(z, complex)[..., None]
        return (z/(z**2-self.poles**2)) @ self.residues

    def green(self, z):
        r = self.t**2
        z = np.asarray(z, complex)
        delta = r*z/(z**2-(self.memory.reference.width*r)**2)
        return 1/(z-delta-self.sigma(z))


def predict_lanczos(mem, t):
    if not np.isfinite(t) or t <= 0 or t >= 1 or not t*t:
        raise ValueError("Require a small positive t")
    s = mem.reference
    n, r = s.n, t*t
    high = 225*s.h/64
    poles = np.r_[np.sqrt(mem.w)*t/2, 2., mem.poles*r]
    extra = r*np.r_[high, mem.residues]
    poles = poles[np.r_[True, extra > 0]]
    extra = extra[extra > 0]
    if extra.sum() >= .25:
        raise ValueError("Outside the guaranteed positive regime")

    def spectrum(mass):
        residues = np.r_[mass-extra.sum(), extra]
        # b0 is the first right vector, b1 is the second left vector.
        matrix = np.vstack([np.r_[t, np.sqrt(residues)], np.diag(np.r_[s.width*r, poles])])
        u, e, vt = np.linalg.svd(matrix, full_matrices=False)
        q = (u[0]*np.tanh(e*s.xi/(2*r))) @ vt
        y = -n*q[0]
        x = n/8-n/4*(matrix[0, 1:] @ q[1:])
        return LanczosPrediction(mem, t, x, y, mass, poles, residues)

    def residual(mass):
        return mass-.25-2*(n-2)*spectrum(mass).x/n
    mass = .25 if n == 2 else brentq(residual, .25, (n-1)/4, xtol=1.e-15)
    return spectrum(mass)


def remainder(s, omega):
    """Causal residual -1/L - g_bath + omega/W without subtracting large terms.

    Combine the two signs explicitly, using exact particle-hole symmetry.
    In the high-frequency tail use a convergent expansion with an omitted
    geometric fraction <= (1/16)^16/(1-1/16) of the first term.
    """
    if s.t is not None:
        raise ValueError("Expected a projected spectrum")
    z = np.asarray(omega, complex)
    flat = z.ravel()
    q, mass = s.poles**2, s.weights
    w = mass.sum()
    out = np.empty(len(flat), complex)
    small = abs(flat) <= 4*np.sqrt(q.max())
    idx = np.flatnonzero(small)
    step = max(1, 262144//len(q))
    for j in range(0, len(idx), step):
        take = idx[j:j+step]
        f = flat[take]
        denom = 1/(f[:, None]**2-q)
        out[take] = (denom @ (mass*q))/(w*f*(denom @ mass))
    if (~small).any():
        f = flat[~small]
        scale = q.max()
        zz = scale/(f*f)
        ratio = q/scale
        v = ratio*mass
        value = np.zeros_like(f)
        term = zz
        for _ in range(16):
            value += v.sum()*term
            term = term*zz
            v = v*ratio
        out[~small] = f*value/(w*(w+value))
    return out.reshape(z.shape)-z/(z**2-s.width**2)


def discrete_nodes(order, levels):
    """Gauss quadrature for the counting measure n=0,...,2^levels-1 in dyadic blocks."""
    if not (isinstance(order, int) and 1 <= order <= 64 and isinstance(levels, int) and 1 <= levels <= 100):
        raise ValueError("Check quadrature order and dyadic cutoff")
    nodes, weights = [np.array([0.])], [np.array([1.])]
    for level in range(levels):
        size = 2.**level
        if size <= order:
            nodes.append(np.arange(size)+size)
            weights.append(np.ones(int(size)))
        else:
            j = np.arange(1., order)
            off = .5*j*np.sqrt((size**2-j**2)/(4*j**2-1))
            e, v = eigh_tridiagonal(np.zeros(order), off)
            nodes.append(e+(3*size-1)/2)
            weights.append(size*v[0]**2)
    return np.concatenate(nodes), np.concatenate(weights)


@dataclass(frozen=True)
class Prediction:
    reference: Spectrum
    t: float
    x: float
    y: float
    mass: float
    main: float
    high: float
    w: float
    cutoff_bound: float  # omitted high-frequency tail of X and Y/t at fixed mass

    def sigma(self, z):
        z = np.asarray(z, complex)
        r = self.t**2
        return (self.main*z/(z*z-self.w*r/4) + self.high*z/(z*z-4)
                + remainder(self.reference, z/r))

    def green(self, z):
        z = np.asarray(z, complex)
        r = self.t**2
        return 1/(z-r*z/(z*z-(self.reference.width*r)**2)-self.sigma(z))


def predict(s, t, order=16, levels=76):
    """Solve the moment closure on the imaginary axis using the full memory."""
    if s.t is not None or not np.isfinite(t) or t <= 0 or t >= 1 or not t*t:
        raise ValueError("Expected scaled spectrum and representable small t")
    n, r, xi = s.n, t*t, s.xi
    w = s.weights.sum()
    high = 225*s.h*r/64
    b = (s.weights @ s.poles**2)/w**2-1
    if min(b, high) < -1.e-11 or high+r*b >= .25:
        raise ValueError("Outside the guaranteed positive regime")
    idx, weights = discrete_nodes(order, levels)
    omega = (2*idx+1)*np.pi/xi
    freq = r*omega
    bath = omega/(omega**2+s.width**2)
    low = -remainder(s, 1j*omega).imag
    if low.min() < -1.e-10:
        raise ArithmeticError("Noncausal projected residual")
    fixed = low+high*freq/(freq**2+4)
    kernel = freq/(freq**2+w*r/4)
    tail = n*xi*max(1., (n-1)/16)/(np.pi**2*r*(2.**levels-.5))

    def solution(mass):
        main = mass-high-r*b
        self_energy = main*kernel+fixed
        measure = weights/(freq+bath+self_energy)
        x = n/8-n*r/xi*(measure @ self_energy)
        y = -4*n*t/xi*(measure @ bath)
        return Prediction(s, t, x, y, mass, main, high, w, tail)

    def residual(mass):
        return mass-.25-2*(n-2)*solution(mass).x/n
    mass = .25 if n == 2 else brentq(residual, .25, (n-1)/4, xtol=1.e-15)
    return solution(mass)


@dataclass(frozen=True)
class IPT:
    energy: np.ndarray
    weights: np.ndarray
    mass: float
    x: float
    y: float

    def green(self, z):
        return (1/(np.asarray(z, complex)[..., None]-self.energy)) @ self.weights


def ipt(n, xi, width, t):
    """Continuous IPT for the identical two-level bath, including Fermi factors."""
    from scipy.special import expit

    from .two_site import symmetric_auxiliary
    if (not isinstance(n, (int, np.integer)) or n < 2 or n % 2 or
            not np.isfinite([xi, width, t]).all() or min(xi, t) <= 0 or width < 0):
        raise ValueError("Expected even N and positive scales with nonnegative splitting")
    r, beta = t*t, xi/(t*t)
    gap = np.hypot(t, width*r)
    p = .5*r/gap**2
    modes = np.array([-gap, 0., gap])
    weights = np.array([p, (width*r/gap)**2, p])
    aux = symmetric_auxiliary(n, beta, 1., modes, weights)
    h = np.zeros((len(aux)+3, len(aux)+3))
    h[3:, 3:] = aux
    h[0, 1] = h[1, 0] = t
    h[1, 2] = h[2, 1] = width*r

    def spectrum(mass):
        h[0, 3] = h[3, 0] = np.sqrt(mass)
        e, v = np.linalg.eigh(h)
        row = (v[0]*expit(-beta*e)) @ v.T
        if abs(row[0]-.5) > 1.e-8:
            raise ArithmeticError("Lost particle-hole symmetry")
        return IPT(e, v[0]**2, mass, n/8+n/2*np.sqrt(mass)*row[3], 2*n*row[1])

    def residual(mass):
        return mass-.25-2*(n-2)*spectrum(mass).x/n

    mass = .25 if n == 2 else brentq(residual, .25, (n-1)/4, xtol=1.e-15)
    return spectrum(mass)
