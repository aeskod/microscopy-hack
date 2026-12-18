"""Ultraviolet checks for a continuous auxiliary problem on the real and imaginary axes.

All energies are measured in units of U. This constructs a trial self-energy,
not a solution of the lattice equations. There is no sampling of the exact
interacting spectral function in this module.
"""
from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.special import expit

from .atomic_chain import Chain


def weighted_triple(x, occupied, empty):
    """Linear, zero-padded triple convolution with the exact multiplier 1+E**4.

    Inputs are masses, not densities. The multiplier keeps tiny contributions
    out of the absolute roundoff floor of the unweighted FFT.
    """
    h = len(x)//2
    if (h < 1 or len(x) != 2*h+1 or empty.shape != x.shape or occupied.shape != x.shape
            or x[0] >= 0 or not np.allclose(x, x[h+1]*np.arange(-h, h+1), rtol=1.e-12, atol=1.e-14)
            or np.any(empty < 0) or np.any(occupied < 0)):
        raise ValueError("Nonnegative weights on a centered uniform grid required")
    n = next_fast_len(6*h+1, real=True)
    out = np.zeros(n//2+1, complex)
    for first, last in ((occupied, empty), (empty, occupied)):
        # The third entry is reflected in energy *before* multiplication by x**k.
        f, g = [rfft(v, n) for v in (first, last[::-1])]
        out += f*f*g
        # Coefficients of the fourth power of the sum of the three energies.
        a, b, c, d = [rfft(first*x**k, n) for k in range(1, 5)]
        out += (2*d*f+8*a*c+6*b*b)*g
        out += (8*c*f+24*a*b)*rfft(last[::-1]*x, n)
        out += 12*(f*b+a*a)*rfft(last[::-1]*x**2, n)
        out += 8*f*a*rfft(last[::-1]*x**3, n)
        out += f*f*rfft(last[::-1]*x**4, n)
        del a, b, c, d
    energy = x[h+1]*np.arange(-3*h, 3*h+1)
    return energy, irfft(out, n)[:6*h+1]/(1+energy**4)


@dataclass(frozen=True)
class Bath:
    beta: float = 2.
    m: float = .55
    strength: float = .8
    gamma: float = .65

    def density(self, x):
        return (self.gamma*self.strength/np.pi)/abs((x+self.m)*(x+1j*self.gamma)-self.strength)**2

    def sample(self, width, step):
        if (min(self.gamma, self.strength, self.beta, step, width) <= 0
                or not np.isfinite([self.gamma, self.strength, self.beta, self.m, step, width]).all()
                or not 32 <= width/step <= 2**18 or width/step != round(width/step)):
            raise ValueError("Invalid Lorentzian bath or spectral window")
        k = int(width/step)
        x = step*np.arange(-k, k+1)
        p = self.density(x)*step
        p[[0, -1]] *= .5
        mass = float(p.sum())
        p /= mass
        occ, hole = p*expit(-self.beta*x), p*expit(self.beta*x)
        n = float(occ.sum())
        e, w = weighted_triple(x, occ, hole)
        w /= n*(1-n)
        if abs(w.sum()-1.) > 1.e-9 or not np.isfinite(w).all() or np.abs(w[w < 0]).sum() > 1.e-10:
            raise ArithmeticError("FFT mass or positivity failure")
        return Trial(self, n, e, w/w.sum(), mass, float(w.sum()))


@dataclass
class Trial:
    bath: Bath
    n: float
    energy: np.ndarray
    weights: np.ndarray
    base_mass: float
    triple_mass: float

    def boundary(self, radius):
        """Principal value from the odd sublattice, density from the central node."""
        h = len(self.energy)//2
        step = self.energy[h+1]
        k = int(round(radius/step))
        if not 0 < k <= h//4 or abs(radius-step*k) > 1.e-11:
            raise ValueError("Need an interior grid point")
        ix = np.array([h+k, h-k])
        odd = slice(1-k % 2, None, 2)
        e = self.energy[ix]
        re = (2/(e[:, None]-self.energy[odd]))@self.weights[odd]
        return e, re-1j*(np.pi/step)*self.weights[ix]

    def tail(self, y):
        """z^4(P-1/z-a/z²-b/z³) without subtraction evaluated at z=i*y."""
        z = 1j*y
        x = self.energy
        return (x**3*(z/(z-x)))@self.weights

    def abel(self, y, atom, eta):
        """Remove the first three moments of F=P/(1-qP) in the integrand."""
        if not np.isfinite(y) or y <= 0 or eta < 0:
            raise ValueError("Positive y and nonnegative eta required")
        e, w = self.energy, self.weights
        a, b = e@w, (e*e)@w
        return corrected(y, a, b, self.tail(y), self.bath.m, atom, eta)

    def observe(self, atom: Chain, eta, radius):
        """Return the real-axis pair and two imaginary-axis tests. Mass is set to one."""
        e, p = self.boundary(radius)
        change = atom.correction(e+1j*1.e-50, self.bath.m, eta)
        boundary = -radius**4*(p/(1+change*p)).imag
        a, b = (self.abel(y, atom, eta) for y in (radius, 2*radius))
        return dict(plus=boundary[0], minus=boundary[1], pplus=-radius**4*p[0].imag,
                    pminus=-radius**4*p[1].imag, mean=-a.imag, filtered=-(2*a-b).imag,
                    difference=np.pi*(b-a).real/np.log(2))


def corrected(y, a, b, t, m, atom, eta):
    """z^4 times the remainder after division by (1-qP), knowing moments of P."""
    z = 1j*y
    u = 1/z
    h = atom.bath(z+1j*eta)
    d = atom.diagonal[1]+m
    q = d+h
    mass = atom.bath_mass
    first, second = a+d, b+2*d*a+d*d+mass
    v = b+t*u
    p = (1+(a+v*u)*u)*u
    extra = v+a*first+second+u*(a*second+v*first+u*v*second)
    # z*(z*h-mass) has a removable cancellation. Use one more Schur complement.
    if mass > 0:
        tail = 0.
        for k in range(len(atom.diagonal)-1, 2, -1):
            tail = atom.squares[k-1]/(z+1j*eta-atom.diagonal[k]-tail)
        chain = z*h*(atom.diagonal[2]-1j*eta+tail)
    else:
        chain = 0.
    return (t+chain+z*h*(a+first)+q*extra)/(1-q*p)


def split_rule(order):
    """Paired intervals, the final one compactified by inversion. No cutoff."""
    if type(order) is not int or not 4 <= order <= 48:
        raise ValueError("Invalid order")
    x, w = np.polynomial.legendre.leggauss(order)
    t, v = .5*(x+1), .5*w
    bounds = [0., .5, 1., 2.]+[4.**k for k in range(1, 16)]
    points, weights = [], []
    for a, b in zip(bounds, bounds[1:]):
        points.extend(a+t*(b-a))
        weights.extend(v*(b-a))
    points.extend(bounds[-1]/t)
    weights.extend(v*bounds[-1]/t**2)
    return np.r_[-np.array(points), points], np.tile(weights, 2)


class DoubleIntegral:
    """Independent infinite-range check. Integrate the third spectral variable analytically.

    If P0 is the occupied measure and R0 the total, the unnormalized
    triple is P0*P0*flip(R0) + (R0-2*P0)*flip(P0)*R0.
    Each term has a full factor R0 or its reflection.
    """
    def __init__(self, bath, order):
        self.bath = bath
        x, w = split_rule(order)
        measure = w*bath.density(x)
        self.mass = float(measure.sum())
        measure /= self.mass
        occ = expit(-bath.beta*x)*measure
        self.n = n = float(occ.sum())
        terms = []
        a = b = 0.
        for first, second, sign in [(occ, occ, -1.), (measure-2*occ, occ, 1.)]:
            weight = np.outer(first, second).ravel()/(n*(1-n))
            take = weight != 0
            e = (x[:, None]-sign*x).ravel()[take]
            m = -sign*bath.m
            val = weight[take]
            a += val@(e+m)
            b += val@((e+m)**2+bath.strength)
            terms.append((e, m, val))
        self.terms, self.a, self.b = terms, a, b

    def transform(self, z, *, residual=False):
        """Return P(z) or z^4 times its remainder after removing moments 0,1,2."""
        if z.imag <= 0:
            raise ValueError("Retarded transform requires Im z > 0")
        result = 0j
        for s, e, weight in self.terms:
            t = z-s
            a = self.bath.strength
            g = 1j*self.bath.gamma
            h = 1/(t-e-a/(t+g))
            if residual:
                # H_j = integral x^j/(t-x) rho(dx). Avoid cancellation at large |t|.
                h1 = (e+a/(t+g))*h
                h2 = e*h1+a*(t/(t+g))*h
                h3 = e*h2+a*(t*h1-g)/(t+g)
                h = z*(h3+s*(3*h2+s*(3*h1+s*h)))
            result += weight@h
        return result

    def abel(self, y, atom, eta):
        return corrected(y, self.a, self.b, self.transform(1j*y, residual=True), self.bath.m, atom, eta)
