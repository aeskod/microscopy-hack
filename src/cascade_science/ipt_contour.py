"""IPT on a horizontal contour, with thermal integrals on the same contour.

Inputs are retarded functions at a strictly positive height below pi/beta.
No continuation to the real line is performed. Units are meV and inverse meV.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import comb, factorial

import numpy as np
from scipy.fft import fft, ifft
from scipy.special import expit, roots_laguerre

from .ipt_reference import atomic_inverse, moment


def fermi(z, beta):
    """Stable also when beta times the real part is much larger than 700."""
    z = np.asarray(z)
    use = z.real >= 0
    x = np.exp(-beta*np.where(use, z, -z))
    return np.where(use, x, 1.)/(1+x)


@lru_cache(maxsize=32)
def sine_weights(order):
    """Approximate 1/y - cot(y/2)/2 by sum_k w[k-1] sin(ky).

    Expand t/(arcsin(t) sqrt(1-t^2)), where t = sin(y/2).
    The constant term cancels. Multiply the remainder by sin(y)/(4t^2).
    """
    if type(order) is not int or not 0 <= order <= 96:
        raise ValueError("Order outside the endpoint correction budget")
    g = [1.]
    den = [1.]
    w = np.zeros(order)
    for n in range(1, order+1):
        v = comb(2*n, n)/4**n
        den.append(v/(2*n+1))
        g.append(v-sum(den[n-k]*g[k] for k in range(n)))
        m = n-1

        def coef(i):
            return (-1)**i*comb(2*m, m+i)/4**m

        for j in range(n):
            w[j] += g[n]*(coef(j)-coef(j+2))*.25
    w.flags.writeable = False
    return w


def panel(z, beta, rms=1., nodes=64):
    """Thermal derivative and first harmonic lock-in, continued *inside* the strip."""
    if beta <= 0 or rms < 0 or nodes < 2 or np.max(abs(np.imag(z))) >= np.pi/beta:
        raise ValueError("Kernel outside its strip of analyticity")
    a = np.arange(1, nodes+1)*np.pi/(nodes+1)
    x = z[..., None]-np.sqrt(2.)*rms*np.cos(a)
    q = np.exp(-beta*np.where(x.real >= 0, x, -x))
    return (q/(1+q)**2) @ (np.sin(a)**2*(2*beta/(nodes+1)))


def disk(x, radius):
    """Euclidean projection, nonexpansive for any admissible target."""
    return x*np.divide(radius, np.maximum(radius, abs(x)), out=np.ones_like(radius), where=radius > 0)


def rational(z, poles, weights):
    return (1/(z[..., None]-poles))@weights


def reference(shift, variance, offset):
    if not (variance >= 0 and np.isfinite([shift, variance, offset]).all()):
        raise ValueError("Invalid reference moments")
    if variance == 0:
        return np.array([-shift]), np.ones(1)
    a = np.sqrt(variance)
    e, v = np.linalg.eigh([[-shift, a], [a, -offset]])
    return e, v[0]**2


@dataclass(frozen=True)
class Line:
    beta: float
    height: float = .75
    step: float = .125
    width: float = 768.
    pad: int = 2
    order: int = 32

    def __post_init__(self):
        if (not np.isfinite([self.beta, self.height, self.width, self.step]).all() or self.beta <= 0
                or not 0 < self.height < np.pi/self.beta or self.step <= 0 or self.width <= 0
                or type(self.pad) is not int or not 2 <= self.pad <= 16):
            raise ValueError("Invalid contour grid or temperature")
        n = int(round(self.width/self.step))
        if (abs(n*self.step-self.width) > 1.e-9 or not 16 <= n <= 2**20
                or type(self.order) is not int or self.order < 0 or self.order > 96):
            raise ValueError("Use a symmetric, finite, uniform grid")
        size = 2*n*self.pad
        dt = 2*np.pi/(self.step*size)
        count = min(size//2, 1+int(36/(self.height*dt)))
        if count <= self.order:
            raise ValueError("Too few times for endpoint correction")
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "dt", dt)
        object.__setattr__(self, "z", self.step*np.arange(-n, n+1)+1j*self.height)
        object.__setattr__(self, "t", dt*np.arange(count))
        object.__setattr__(self, "decay", np.exp(-self.height*self.t))
        object.__setattr__(self, "fermi", fermi(self.z, self.beta))
        object.__setattr__(self, "indices", np.arange(-n, n+1) % size)
        object.__setattr__(self, "weights", sine_weights(self.order)*.5)

    def transform(self, values):
        """h times the Fourier sum on [-width,width], using half endpoints."""
        if values.shape[-1] != len(self.z):
            raise ValueError("Invalid line length")
        buf = np.zeros(values.shape[:-1]+(self.size,), complex)
        buf[..., self.indices] = values
        buf[..., self.indices[[0, -1]]] *= .5
        return self.step*fft(buf, axis=-1, overwrite_x=True)

    def retarded(self, y):
        """Positive-time Laplace integral on the line, with a cotangent correction.

        y[j] is exp(-height*t[j]) times the Fourier transform of a real
        spectral measure. Negative time values for the correction follow by
        conjugation of the *undamped* transform.
        """
        if y.shape != self.t.shape:
            raise ValueError("Wrong time samples")
        vals = np.zeros(self.size, complex)
        vals[:len(y)] = y
        vals[0] *= .5
        if self.order:
            ii = np.arange(1, self.order+1)
            vals[ii] += self.weights*y[ii]
            vals[-ii] = -self.weights*y[ii].conj()/self.decay[ii]**2
        return (-1j*self.dt)*ifft(vals, norm="forward", overwrite_x=True)[self.indices]

    def trace(self, g, poles=None, weights=None):
        """Fermi occupation or trace of a decaying product with optional pole subtraction."""
        extra = 0.
        if poles is not None:
            g = g-rational(self.z, poles, weights)
            extra = expit(-self.beta*poles)@weights
        return extra-np.trapezoid((g*self.fermi).imag, dx=self.step)/np.pi

    def matsubara(self, g, count, poles, weights):
        """Evaluate at higher points by the Poisson semigroup and a reference subtraction."""
        y = (np.arange(count)+.5)*(2*np.pi/self.beta)
        q = rational(self.z, poles, weights)
        a = -(g-q).imag/np.pi
        return rational(1j*y, poles, weights)+np.array([
            np.trapezoid(a/(1j*u-self.z), dx=self.step) for u in y
        ])

    def response(self, bias, *, beta=None, rms=1., nodes=64):
        """Matrix K such that -Im(K @ g) gives the broadened observable at requested biases."""
        beta = self.beta if beta is None else beta
        bias = np.atleast_1d(bias)
        edge = np.sqrt(2.)*rms+40/beta
        if np.max(abs(bias))+edge >= self.width or beta*self.height >= np.pi:
            raise ValueError("Instrument window or analytic strip exceeded")
        kernels = np.zeros((len(bias), len(self.z)), complex)
        for row, b in zip(kernels, bias, strict=True):
            i = abs(self.z.real-b) < edge
            row[i] = panel(self.z[i]-b, beta, rms, nodes)*(self.step/np.pi)
        return kernels


@lru_cache(maxsize=3)
def completion(line, order, nodes):
    """Half-line discrete Fourier sums for inverse powers of real frequency.

    Use the Gamma integral of (1+j*h/W)^(-p), then sum a geometric
    series in j. The boundary term at j=0 enters with half its weight.
    """
    if (line.beta*line.width < 42 or type(order) is not int or not 6 <= order <= 16
            or type(nodes) is not int or not 16 <= nodes <= 192):
        raise ValueError("Invalid edge completion")
    active = np.flatnonzero(abs(line.z.real) >= .65*line.width)
    powers = np.arange(4, order+1)
    v = (line.width/line.z[active].real[:, None])**powers
    project = np.linalg.pinv(v, rcond=1.e-13)
    u, w = roots_laguerre(nodes)
    c = np.array([w*u**(p-1)/factorial(int(p-1)) for p in powers])
    out = np.empty((len(c), len(line.t)), complex)
    for i in range(0, len(line.t), 1024):
        t = line.t[None, i:i+1024]
        q = line.step*(u[:, None]/line.width+1j*t)
        out[:, i:i+1024] = c@(-1/np.expm1(-q)-.5)
    out *= line.step*np.exp(-1j*line.width*line.t)
    return active, project, np.stack([(-1.)**powers[:, None]*out.conj(), out])


class SecondOrder:
    """Evaluate the thermal triple sum without returning to a real-frequency pole grid."""

    def __init__(self, line, u, *, shift, variance, offset=0., flavors=8, edge=0, nodes=80):
        if flavors < 2 or u <= 0:
            raise ValueError("Positive U and two or more flavors required")
        self.grid = line
        self.scale = (flavors-1)*u*u
        self.poles, self.weights = reference(shift, variance, offset)
        self.ref = rational(line.z, self.poles, self.weights)
        e = np.exp(-1j*line.t[:, None]*self.poles)*line.decay[:, None]
        self.thermal = np.stack([line.fermi, fermi(-line.z, line.beta)])
        self.add = np.array([e@(self.weights*expit(sign*line.beta*self.poles)) for sign in (-1, 1)])
        self.rev = -np.arange(len(line.t))
        self.completion = completion(line, edge, nodes) if edge else None

    def amplitudes(self, g):
        m = self.grid
        diff = g-self.ref
        y = m.transform(self.thermal*diff)
        val = m.decay**2*y[:, self.rev].conj()-y[:, :len(m.t)]
        if self.completion is not None:
            active, project, sums = self.completion
            coeff = project@diff[active]
            val += (coeff.conj()@sums)*m.decay**2-coeff@sums
        return self.add+val/(2j*np.pi)

    def time(self, g, *, project=True):
        a, b = self.amplitudes(g)
        decay = self.grid.decay
        overflow = max(0., float(max((abs(a)-decay).max(), (abs(b)-decay).max())))
        if project:
            a, b = disk(a, decay), disk(b, decay)
        y = self.scale*(a*a*b.conj()+b*b*a.conj())/decay**2
        return y, dict(n0=float(a[0].real), total=float(a[0].real+b[0].real),
                       q=float(y[0].real), overflow=overflow)

    def evaluate(self, g):
        y, diag = self.time(g)
        return self.grid.retarded(y), diag


class Dynamic:
    """THF feedback with specified static fields and a prescribed self-energy mass."""

    def __init__(self, line, lattice, p, *, mu, mu_f, mu_c, mt, n, pair, gamma=1., edge=12):
        self.line, self.lattice, self.model = line, lattice, p
        self.mu, self.mf, self.mc, self.mt = mu, mu_f, mu_c, mt
        self.n, self.pair, self.gamma = n, pair, gamma
        self.mass = moment(n, pair, p.u)
        if not 0 < n < 1 or not self.mass > 0 or gamma < 0:
            raise ValueError("Unphysical input to the dynamic equation")
        self.offset = mu-mu_f
        self.shift = mu_f-7*p.u*(n-.5)
        self.inv = atomic_inverse(line.z, line.beta, p.u, mu)
        self.den = self.inv-(line.z+mt+self.offset)
        self.kernel = SecondOrder(line, p.u, shift=mt, variance=lattice.variance, offset=mu_c, edge=edge)

    def green(self, s):
        z = self.line.z
        f, c = z+self.shift-s, z+self.mc+1j*self.gamma
        if f.imag.min() <= 0 or not np.isfinite(f).all():
            raise ArithmeticError("Left the retarded domain")
        g, gc = self.lattice.green(f, c)
        return g, gc, 1/(1/g+s-self.shift+self.mt)

    def step(self, s):
        g, gc, g0 = self.green(s)
        s2, diag = self.kernel.evaluate(g0)
        if not diag["q"] > 0:
            raise ArithmeticError("Nonpositive thermal mass")
        update = self.mass*s2/(diag["q"]+self.den*s2)
        if not np.isfinite(update).all():
            raise ArithmeticError("Non-finite update")
        diff = abs(update-s)
        r = dict(ds=float(diff.max()), relative=float(diff.max()/abs(update).max()),
                 peak=float(self.line.z[diff.argmax()].real), imag=float(update.imag.max()), **diag)
        return update, r, (g, gc, g0, s2)

    def solve(self, initial=None, *, mix=.45, tol=1.e-8, steps=160, depth=5):
        if not 0 < mix <= 1 or steps <= 0 or tol <= 0 or not 0 <= depth <= 20:
            raise ValueError("Invalid iteration controls")
        s = self.mass/self.inv if initial is None else np.asarray(initial, complex)
        if s.shape != self.line.z.shape:
            raise ValueError("Incorrect initial state")
        xs, rs, rows = [], [], []
        for k in range(steps):
            update, r, fields = self.step(s)
            rows.append(dict(index=k, **r))
            if r["ds"] <= tol or k+1 == steps:
                return s, fields, rows
            residual = update-s
            xs.append(s)
            rs.append(residual)
            if len(xs) > depth+1:
                xs.pop(0)
                rs.pop(0)
            candidate = s+mix*residual
            if len(xs) > 1:
                dr = np.diff(rs, axis=0).T
                dx = np.diff(xs, axis=0).T
                # Real coefficients preserve causal conjugation across the two contours.
                y = np.linalg.lstsq(np.vstack([dr.real, dr.imag]), np.r_[residual.real, residual.imag],
                                    rcond=1.e-10)[0]
                trial = candidate-(dx+mix*dr)@y
                if (trial.imag.max() < .25*self.line.height
                        and abs(trial-s).max() <= 8*r["ds"]):
                    candidate = trial
            if candidate.imag.max() >= self.line.height:
                raise ArithmeticError("Step failed the causal domain test")
            s = candidate
